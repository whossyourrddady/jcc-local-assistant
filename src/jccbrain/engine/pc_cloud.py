"""Four PC model calls share one asynchronous transport and usage ledger."""
from __future__ import annotations

import asyncio
import json
import logging
from concurrent.futures import Future
from datetime import datetime
from threading import Thread
from time import perf_counter
from typing import TYPE_CHECKING

import httpx

from jccbrain.core import paths
from jccbrain.core.pc_ai import SCHEMAS, CallType, conforms
from jccbrain.engine.llm import CompletionError, _uses_openai_api

if TYPE_CHECKING:
    from collections.abc import Callable

    from jccbrain.core.pc_ai import DecisionScope
    from jccbrain.engine.llm import LLMClient

log = logging.getLogger(__name__)

RATES = {
    'gpt-6-luna': (.10, .01, .50),
    'gpt-6.1-terra': (1., .05, 5.),
    'gpt-6.2-sol': (2., .10, 10.),
    'gpt-6.2-astra': (8., .40, 40.),
}

# Maximum elapsed seconds, completion tokens and settings budget field.
LIMITS = {
    CallType.SCOUT_PLAN: (2.5, 180, 'auto_scout_budget_usd'),
    CallType.LOBBY_ROUTE: (6., 680, 'auto_scout_budget_usd'),
    CallType.STRATEGY_ARB: (4., 350, 'auto_strategy_budget_usd'),
    CallType.MANUAL_CHAT: (None, 640, 'manual_budget_usd'),
}


def _cost(rates: tuple[float, float, float], tier: str, prompt: int, cached: int, completion: int) -> float:
    standard, cached_rate, output = rates
    multiplier = 2 if tier in ('fast', 'priority') else 1
    return multiplier * ((prompt - cached) * standard + cached * cached_rate + completion * output) / 1_000_000


class PcCloud:
    def __init__(self):
        self._started = Future()
        self._worker = Thread(target=self._run, name='pc-coach-ai', daemon=True)
        self._worker.start()

    def _run(self):
        loop = None
        try:
            loop = asyncio.new_event_loop()
            self._http = httpx.AsyncClient(timeout=None)
        except (OSError, ValueError) as exc:
            if loop is not None:
                loop.close()
            self._started.set_exception(CompletionError('network_error', '无法启动模型连接'))
            log.warning('模型连接事件循环初始化失败（%s）', type(exc).__name__)
            return
        asyncio.set_event_loop(loop)
        self._reservations = {}
        self._ledger_failed = False
        self._started.set_result(loop)
        loop.run_forever()
        tasks = asyncio.all_tasks(loop)
        for task in tasks:
            task.cancel()
        if tasks:
            loop.run_until_complete(asyncio.gather(*tasks, return_exceptions=True))
        loop.run_until_complete(self._http.aclose())
        loop.close()

    def close(self):
        def stop(started):
            if started.exception() is None:
                loop = started.result()
                loop.call_soon_threadsafe(loop.stop)

        self._started.add_done_callback(stop)

    def submit(self, client, kind, scope, messages, prefix_hash, *, scout_batch=None, on_text=None):
        answer = Future()

        def transfer(done):
            if done.cancelled():
                answer.cancel()
            elif answer.set_running_or_notify_cancel():
                error = done.exception()
                if error is None:
                    answer.set_result(done.result())
                else:
                    answer.set_exception(error)

        def start(started):
            if answer.cancelled():
                return
            error = started.exception()
            if error is not None:
                transfer(started)
                return
            call = self._call(client, kind, scope, messages, prefix_hash, scout_batch, on_text)
            request = asyncio.run_coroutine_threadsafe(call, started.result())
            answer.add_done_callback(lambda done: request.cancel() if done.cancelled() else None)
            request.add_done_callback(transfer)

        self._started.add_done_callback(start)
        return answer

    async def _call(self, client: LLMClient, kind: CallType, scope: DecisionScope, messages: list[dict[str, str]],
                    prefix_hash: str, scout_batch: int | None, on_text: Callable[[str], None] | None) -> str | dict:
        start = perf_counter()
        cfg = client.cfg
        now = datetime.now().astimezone()
        elapsed, max_tokens, budget = LIMITS[kind]
        max_tokens = min(cfg.max_tokens, max_tokens)
        ledger = None
        day = now.date().isoformat()
        direct = _uses_openai_api(cfg)
        model = cfg.model
        rates = RATES.get(model) if direct else None
        actual = {}
        reservation = 0.
        status = 'ok'
        tier = cfg.service_tier if direct else ''
        reservation_key = (day, budget)

        def receive_usage(meta):
            if isinstance(meta.get('usage'), dict):
                actual.update(meta['usage'])
            if direct and meta.get('service_tier'):
                actual['service_tier'] = meta['service_tier']

        try:
            if self._ledger_failed:
                raise CompletionError('ledger_error', '用量账本不可用，已停止云端请求')
            try:
                ledger = paths.var_dir() / 'ai_usage.jsonl'
                ledger.open('a', encoding='utf-8').close()
                spent = self._spent(ledger, day, budget)
            except (OSError, ValueError) as exc:
                self._ledger_failed = True
                log.error('无法读取模型用量账本（%s）', type(exc).__name__)
                raise CompletionError('ledger_error', '用量账本不可用，已停止云端请求') from exc
            if cfg.provider != 'openai' or not cfg.model or not client.api_key:
                raise CompletionError('unavailable', '请先设置 OpenAI 兼容接口、模型和密钥')
            if rates is None and min(cfg.manual_input_rate, cfg.manual_output_rate) > 0:
                rates = (cfg.manual_input_rate, cfg.manual_input_rate, cfg.manual_output_rate)
            schema = SCHEMAS.get(kind)
            reserved = self._reservations.get(reservation_key, 0.)
            limit = getattr(cfg, budget)
            if spent + reserved >= limit:
                raise CompletionError('budget_exceeded', '本次请求可能超过今天的预算')
            if rates is not None:
                incoming = sum(len(message['content'].encode('utf-8')) + 24 for message in messages)
                if schema:
                    incoming += len(json.dumps(schema, ensure_ascii=False).encode('utf-8'))
                upper = _cost(rates, tier, incoming, 0, max_tokens)
                if spent + reserved + upper > limit:
                    raise CompletionError('budget_exceeded', '本次请求可能超过今天的预算')
                reservation = upper
                self._reservations[reservation_key] = reserved + reservation
            async with asyncio.timeout(min(cfg.timeout_s, elapsed) if elapsed is not None else cfg.timeout_s):
                text = await client.pc_completion(self._http, messages, max_tokens, schema=schema,
                                                  on_text=on_text, on_usage=receive_usage)
            if schema:
                result = json.loads(text)
                if not conforms(result, schema['schema']):
                    raise CompletionError('schema_error', '模型返回的结构无效')
                return result
            return text
        except CompletionError as exc:
            status = exc.status
            raise
        except asyncio.CancelledError:
            status = 'cancelled'
            raise
        except (TimeoutError, httpx.TimeoutException) as exc:
            status = 'timeout'
            raise CompletionError(status, '模型回答超时') from exc
        except (httpx.RequestError, OSError) as exc:
            status = 'network_error'
            raise CompletionError(status, '模型连接失败') from exc
        except (ValueError, TypeError, AttributeError, IndexError) as exc:
            status = 'schema_error'
            raise CompletionError(status, '模型返回的结构无效') from exc
        finally:
            if reservation:
                self._reservations[reservation_key] -= reservation
            prompt, completion = actual.get('prompt_tokens'), actual.get('completion_tokens')
            details = actual.get('prompt_tokens_details')
            cached = details.get('cached_tokens') if isinstance(details, dict) else None
            valid_usage = all(type(value) is int and value >= 0 for value in (prompt, completion))
            cached = cached if valid_usage and type(cached) is int and 0 <= cached <= prompt else None
            tier = actual.get('service_tier', tier)
            # 未知模型的费用估算为 None，保留服务商回报的 Token 用量。
            estimated_cost = _cost(rates, tier, prompt, cached or 0, completion) if rates and valid_usage else None
            # 有单价但计费片段未返回时，保留请求前的预留额。
            unreported = status in ('ok', 'cancelled', 'timeout', 'network_error', 'stream_error', 'schema_error', 'empty')
            estimated = reservation if estimated_cost is None and unreported else 0.
            if ledger is not None and not self._ledger_failed:
                try:
                    with ledger.open('a', encoding='utf-8') as stream:
                        stream.write(json.dumps({
                            'ts': now.isoformat(timespec='seconds'), 'date': day, 'game_id': scope.game_id,
                            'stage_round': scope.stage, 'decision_epoch': scope.epoch, 'scout_batch_id': scout_batch,
                            'call_type': kind.value, 'model': model, 'prefix_hash': prefix_hash, 'status': status,
                            'budget_pool': budget, 'prompt_tokens': prompt, 'cached_tokens': cached,
                            'completion_tokens': completion,
                            'cache_hit_ratio': cached / prompt if cached is not None and prompt else None,
                            'latency_ms': round((perf_counter() - start) * 1000), 'service_tier': tier,
                            'cost_usd': estimated_cost, 'reserved_usd': estimated,
                        }, ensure_ascii=False) + '\n')
                except OSError:
                    self._ledger_failed = True
                    log.exception('写入模型用量失败，已停止后续云端请求')

    @staticmethod
    def _spent(ledger, day, budget):
        paths_to_read = [ledger]
        if budget == 'manual_budget_usd':
            paths_to_read.append(ledger.with_name('consultations.jsonl'))
        total = 0.
        for path in paths_to_read:
            if path.is_file():
                with path.open(encoding='utf-8') as stream:
                    for line in stream:
                        row = json.loads(line)
                        if row['date'] == day and row.get('budget_pool', 'manual_budget_usd') == budget:
                            total += row.get('cost_usd') or row.get('reserved_usd') or row.get('usd', 0.)
        return total
