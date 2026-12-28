#!/usr/bin/env python3
"""Collect normal-path CUDA kernel activity on the isolated graph-trace server.

Nsight's raw reports can contain process information. Keep them in the disposable container, only export
aggregate kernel names, durations and counts. Activity timing is not physical memory bandwidth or throughput.
"""
import argparse
import inspect
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import urlsplit
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import client
import visioncheck
from receipts import write_receipt


def kv_bytes(n):
    """Logical K+V input to 10 attention layers, not memory-controller traffic (cache hits included)."""
    dense = min(n, 2048)
    full, tail = divmod(n-dense, 4)
    keys = dense*(dense+1)//2 + (n-dense)*2048 + 6*full + tail*(tail+1)//2
    return keys * 10 * 2 * 256 * 2 * 2


def summarize(db):
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if 'CUPTI_ACTIVITY_KIND_KERNEL' not in tables:
        raise ValueError('no kernel records')
    busy = last = total = nodes = 0
    cursor = db.execute('SELECT start,end,graphNodeId FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start')
    for start, end, node in cursor:
        if end < start:
            raise ValueError('bad duration')
        busy += max(0, end - max(start, last))
        last = max(end, last)
        total += end - start
        nodes += bool(node)
    if not total:
        raise ValueError('no kernel duration')
    kernels = db.execute('''SELECT s.value,count(*),sum(k.end-k.start) FROM CUPTI_ACTIVITY_KIND_KERNEL k
                            JOIN StringIds s ON s.id=k.shortName GROUP BY k.shortName ORDER BY 3 DESC LIMIT 32''')
    stats = {'summed_ms': total/1e6, 'busy_ms': busy/1e6, 'graph_nodes': nodes,
             'kernels': [[name, count, ns/1e6] for name, count, ns in kernels]}
    rows, ns = db.execute('''SELECT sum(k.gridX), sum(k.end-k.start) FROM CUPTI_ACTIVITY_KIND_KERNEL k
                             JOIN StringIds s ON s.id=k.shortName WHERE s.value='fn_attn_fused' ''').fetchone()
    if rows and rows % 10 == 0 and ns:
        stats.update(fused_rows=rows//10, logical_kv_GBps=kv_bytes(rows//10)/ns)
    for table in ('SYNCHRONIZATION', 'MEMCPY'):
        name = 'CUPTI_ACTIVITY_KIND_' + table
        if name in tables:
            count, ns = db.execute('SELECT count(*),sum(end-start) FROM ' + name).fetchone()
            stats[table.lower()] = {'calls': count, 'summed_ms': (ns or 0)/1e6}
    return stats


def capture(container, messages, tokens):
    base = '/tmp/qualification-' + uuid.uuid4().hex
    def command(*cmd):
        try:
            return subprocess.check_output(['docker', 'exec', container, *cmd], timeout=240, stderr=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            raise client.ApiError('Nsight collection or export failed; inspect the private trial container') from None
    command('nsys', 'start', '--session=tf-normal', '--sample=none', '--cpuctxsw=none', '--export=sqlite', '--output='+base)
    try:
        reply = client.chat(messages, max_tokens=tokens, ignore_eos=True, seed=4321)
    finally:
        command('nsys', 'stop', '--session=tf-normal')
    if (reply.cached_tokens != 0 or reply.finish_reason != 'length' or not reply.token_sha
            or reply.usage.get('completion_tokens') != tokens or reply.tensorfold.get('drafts') is not True):
        raise client.ApiError('trace workload did not finish as a cold drafted request')
    worker = 'import sqlite3, sys, json\n' + inspect.getsource(kv_bytes) + '\n' + inspect.getsource(summarize) + '''
with sqlite3.connect('file:'+sys.argv[1]+'.sqlite?mode=ro',uri=True) as db:
    try:
        print(json.dumps(summarize(db)))
    except (ValueError,sqlite3.Error):
        print('null')
'''
    stats = json.loads(command('python3', '-I', '-c', worker, base))
    if not stats:
        raise client.ApiError('profile has no usable CUDA kernel activities; no timing claimed')
    if stats.get('fused_rows', 0) > reply.prompt_tokens:
        raise client.ApiError('cannot attribute fused attention launches to this prompt alone')
    return dict(stats, prompt=reply.prompt_tokens, output=tokens, prefill_s=reply.prefill_seconds,
                wall_s=reply.seconds, token_sha=reply.token_sha)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--receipt', type=Path, required=True)
    p.add_argument('--sizes', type=int, nargs='+', default=[8192, 65536, 250000])
    p.add_argument('--tokens', type=int, default=64)
    p.add_argument('--vision', action='store_true')
    a = p.parse_args(argv)
    url = urlsplit(client.API_URL)
    if not os.getenv('API_KEY') or url.hostname != '127.0.0.1' or not url.port:
        p.error('use the keyed 127.0.0.1 qualification endpoint')
    if not 16 <= a.tokens <= 512 or any(n < 256 or n > 250000 for n in a.sizes):
        p.error('use 256–250000 prompt tokens and 16–512 output tokens')
    try:
        details = subprocess.check_output(['docker','inspect','--type','container','-f',
              '{{.Id}} {{index .Config.Labels "tf.recipe"}} {{json .Args}}','qwen4-qualification'],
              stderr=subprocess.DEVNULL, text=True, timeout=10)
        container, owner, raw = details.split(' ', 2)
        args = json.loads(raw)
        if (not re.fullmatch('[a-f0-9]{64}', container) or owner != 'qwen4-a3b-tensorfold' or '--session-new=tf-normal' not in args
                or args[args.index('--port')+1] != str(url.port) or args[args.index('--host')+1] != '127.0.0.1'):
            raise ValueError
    except (ValueError, IndexError, subprocess.SubprocessError, OSError):
        raise client.ApiError('need the owned graph-trace trial on this port') from None
    if client.load_counts(client.settled_load()) != (0, 0):
        raise client.ApiError('trace requires an idle dedicated service')
    cpt, verified = client.calibrate(client.sentence, 83)
    if not verified:
        raise client.ApiError('tokenizer required')
    doc = {'schema':'normal-graphs-v1', 'model':client.model_id(), 'version':client.server_version(), 'samples':[]}
    for size in [*a.sizes, *([0] if a.vision else [])]:
        if size:
            content = ' '.join(client.filler_units(client.sentence, size, 153 + size, cpt)) + '\nSummarize these events.'
        else:
            content = [visioncheck.image_part(visioncheck.png(width=800, height=600)),
                       {'type':'text', 'text':'Describe the layout in detail.'}]
        row = capture(container, [{'role':'user', 'content':content}], a.tokens)
        row['workload'] = 'text' if size else 'image'
        doc['samples'].append(row)
        print(row['workload'], row['prompt'], row['graph_nodes'], 'graph nodes,', round(row['busy_ms'], 2), 'ms busy', flush=True)
        write_receipt(a.receipt, doc)
    # The tower can run eagerly. Require actual tower kernels on the visual request and actual graph
    # nodes for every text request; expose the node count (including zero) separately for both.
    for row in doc['samples']:
        if row['workload'] == 'image':
            if not any(k.startswith('tf_qv_attention') for k, _, _ in row['kernels']):
                return client.UNCHECKED
        elif not row['graph_nodes']:
            return client.UNCHECKED
    return client.PASS


if __name__ == '__main__':
    client.run(main)
