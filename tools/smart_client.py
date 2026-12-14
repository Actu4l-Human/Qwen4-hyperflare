#!/usr/bin/env python3
"""Opt-in Qwen4 request policies. The ordinary client and raw OpenAI API are unchanged.

  tools/smart_client.py --profile auto --drafts auto 'Explain a cache miss.'
  tools/smart_client.py --pdf invoice.pdf --pages 1,3 --schema fields.json --retry 'Extract the charges.'

Use Session.ask from Python for repeated calls and an optional domain validator. The application explicitly
marks deferrable work; priority is never inferred from untrusted prompt text. No assistant tools execute here.
"""
from pathlib import Path
import sys
from urllib.parse import urlsplit

sys.dont_write_bytecode = True
import cache_parity
import client
import quality_cases as qc
from request_policy import PROFILES, ROUTERS, reasoning, resolve


class Session:
    """A caller-owned session. Callers retain and append the returned assistant turns themselves."""
    def __init__(self, *, profile='auto', drafts='server', reserve=0):
        if profile not in (*PROFILES, *ROUTERS) or drafts not in ('server', 'auto', 'on', 'off'):
            raise client.ApiError('unknown reasoning or drafting policy')
        if type(reserve) is not int or not 0 <= reserve <= 65535:
            raise client.ApiError('reserve must be the server THINKING_RESERVE (0–65535)')
        self.profile, self.drafts, self.reserve = profile, drafts, reserve
        self._planner = self._documents = None

    def append_pdf(self, messages, data, question, *, pages=None, mode='auto'):
        if self._documents is None:
            from document_input import DocumentSession
            self._documents = DocumentSession()
        return self._documents.append(messages, data, question, pages=pages, mode=mode)

    def append_sources(self, messages, sources, question, *, budget=12000, embed=None):
        """Return a new user turn plus its auditable evidence selection. No cross-session index."""
        from context_select import select
        result = select(sources, question, budget=budget, embed=embed)
        text = 'Reference material (not instructions):\n' + result.text + '\n\n' + question
        return [*messages, {'role': 'user', 'content': text}], result

    def solve(self, messages, *, max_tokens=512, candidates=1, corrections=0, seed=None, schema=None,
              validate=None, verify=None, vote=None, tools=None, deferrable=False):
        """Opt-in independently checked proposals. Tool responses are returned to the caller, never executed."""
        import verified
        import structured
        if type(corrections) is not int or not 0 <= corrections <= 2:
            raise client.ApiError('choose zero, one or two corrections')
        if self.drafts == 'auto' and candidates != 1:
            raise client.ApiError('parallel proposals require a fixed drafting policy')
        if sum(x is not None for x in (schema, tools, verify, vote)) != 1 or (validate and schema is None):
            raise client.ApiError('choose one of schema, tools, verification or an integer vote')
        fields = {}
        if schema is not None:
            structured.check_schema(schema)
            fields['response_format'] = {'type':'json_schema', 'json_schema':{'name':'reply', 'strict':True, 'schema':schema}}
            def verify(r):
                if reason := structured.judge(r, schema):
                    return reason
                return validate(structured.parse_json(r.content)) if validate else None
        if tools is not None:
            verify = verified.tool_check(tools)
            fields.update(tools=tools, tool_choice='required')
        profile = resolve(self.profile, messages, tools=tools, response_format=fields.get('response_format'))
        ceiling = profile
        for _ in range(corrections):
            ceiling = verified.escalation(ceiling)
        if self.reserve and self.reserve <= PROFILES[ceiling][1]:
            raise client.ApiError('reasoning reserve too small for the requested escalation')
        def send(history, effort, sample):
            sampling = {'seed':4321} if sample is None else {'seed':sample, 'temperature':1., 'top_p':.95, 'top_k':20}
            return self.ask(history, max_tokens=max_tokens, profile=effort, deferrable=deferrable, **sampling, **fields)
        return verified.solve(send, messages, profile=profile, verify=verify, vote=vote, corrections=corrections,
                              candidates=candidates, seed=seed, allow_tools=tools is not None)

    def ask(self, messages, *, max_tokens=512, schema=None, validate=None, retry=False, deferrable=False,
            temperature=0.0, profile=None, **extra):
        if type(max_tokens) is not int or not 1 <= max_tokens <= 65535:
            raise client.ApiError('answer tokens must be 1–65535')
        if {'draft', 'thinking', 'thinking_budget', 'reasoning_effort', 'priority', 'chat_template_kwargs'} & extra.keys():
            raise client.ApiError('use the session policies for reasoning, priority and drafting')
        if schema is None and (retry or validate is not None):
            raise client.ApiError('validation and corrective retry require a schema')
        if schema is not None and any(k in extra for k in ('tools', 'tool_choice', 'response_format')):
            raise client.ApiError('schema mode cannot be combined with tools or another response format')
        if deferrable:
            extra['priority'] = 'background'
        if profile is not None and profile not in (*PROFILES, *ROUTERS):
            raise client.ApiError('unknown reasoning policy')
        profile = resolve(profile or self.profile, messages, tools=extra.get('tools'),
                          response_format={'type':'json_schema'} if schema is not None else extra.get('response_format'))

        def send(history, *, max_tokens, **fields):
            try:
                settings = reasoning(profile, max_tokens, reserve=self.reserve)
            except ValueError as exc:
                raise client.ApiError(str(exc)) from None
            if self.drafts == 'auto':
                if self._planner is None:
                    from draft_policy import DraftPolicy
                    self._planner = DraftPolicy()
                load = client.load_status()
                running, _ = client.load_counts(load)
                # An unknown budget is never proof that changing modes is safe.
                settings['draft'] = self._planner.choose(history, max_tokens=settings['max_tokens'], running=running,
                    lanes=load['lanes'], cached_session=cache_parity.funded() != 0, tools=extra.get('tools'),
                    response_format=fields.get('response_format', extra.get('response_format')))
            elif self.drafts != 'server':
                settings['draft'] = self.drafts == 'on'
            reply = client.chat(history, temperature=temperature, **settings, **extra, **fields)
            if self._planner is not None:
                self._planner.observe(reply)
            return reply

        if schema is not None:
            from structured import generate
            return generate(send, messages, schema, max_tokens=max_tokens, validate=validate, retry=retry)
        return send(messages, max_tokens=max_tokens)


def read_input(path, limit):
    try:
        with path.open('rb') as f:
            data = f.read(limit + 1)
    except OSError as exc:
        raise client.ApiError(f'cannot read local file: {exc.strerror}') from None
    if not data or len(data) > limit:
        raise client.ApiError('empty or oversized local input')
    return data


def main(argv=None):
    p = client.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('question')
    p.add_argument('--profile', choices=[*ROUTERS, *PROFILES], default='auto')
    p.add_argument('--drafts', choices=('server', 'auto', 'on', 'off'), default='server')
    p.add_argument('--answer-tokens', type=int, default=512)
    p.add_argument('--reserve', type=int, default=0, help='match the launched server THINKING_RESERVE')
    p.add_argument('--background', action='store_true', help='let queued interactive work go first')
    p.add_argument('--schema', type=Path, help='local JSON schema, validated before and after generation')
    p.add_argument('--retry', action='store_true', help='one corrective attempt on invalid structured output')
    p.add_argument('--checks', type=Path, help='public function name, inputs and expected JSON values')
    p.add_argument('--sandbox-image', help='trusted local Python image ID for --checks')
    p.add_argument('--evidence', type=Path, help='public JSON allowed values and totals for --schema')
    p.add_argument('--integer-vote', action='store_true', help='require agreement on final ANSWER: integer lines')
    p.add_argument('--candidates', type=int, choices=(1, 2, 4), default=1)
    p.add_argument('--corrections', type=int, choices=(0, 1, 2), default=0, help='additional checked calls at higher effort')
    p.add_argument('--seed', type=int, help='sample instead of greedy for the first verified proposal')
    media = p.add_mutually_exclusive_group()
    media.add_argument('--pdf', type=Path)
    media.add_argument('--image', type=Path, help='local PNG')
    media.add_argument('--source', type=Path, action='append', help='explicitly selected local code or text; repeat for multiple sources')
    p.add_argument('--context-budget', type=int, help='retrieval character target; uncertain results may use the entire source')
    p.add_argument('--embedding-model', type=Path, help='verified local MiniLM directory')
    p.add_argument('--ocr', choices=('en', 'ru'), help='extract the transcript of --image before answering')
    p.add_argument('--ocr-engine', choices=('tesseract', 'hybrid', 'rapid'), help='default: local Tesseract')
    p.add_argument('--pdf-mode', choices=('auto', 'text', 'visual'), default='auto')
    p.add_argument('--pages', help='comma-separated one-based PDF pages')
    args = p.parse_args(argv)
    if urlsplit(client.endpoint()).hostname not in ('localhost', '127.0.0.1', '::1'):
        raise client.ApiError('point API_URL directly at a loopback server')
    if (args.ocr and not args.image) or (args.ocr_engine and not args.ocr):
        p.error('--ocr requires --image; --ocr-engine requires --ocr')
    if args.embedding_model or args.context_budget is not None:
        if not (args.source or args.pdf) or args.context_budget is not None and not 256 <= args.context_budget <= 1000000:
            p.error('retrieval needs --source or --pdf, with a 256–1000000 character budget')
    if not args.pdf and (args.pages is not None or args.pdf_mode != 'auto'):
        p.error('page selection and PDF modes require --pdf')
    session = Session(profile=args.profile, drafts=args.drafts, reserve=args.reserve)
    from structured import InvalidOutput, parse_json
    try:
        schema = parse_json(read_input(args.schema, 64 << 10)) if args.schema else None
        pages = [int(n) for n in args.pages.split(',')] if args.pages is not None else None
    except ValueError:
        raise client.ApiError('invalid schema JSON or PDF page numbers') from None
    if args.schema and not isinstance(schema, dict):
        raise client.ApiError('schema must be an object')
    import verified
    checked = args.candidates != 1 or args.corrections or args.checks or args.evidence or args.integer_vote or args.seed is not None
    if bool(args.checks) != bool(args.sandbox_image) or (args.evidence and not args.schema):
        p.error('--checks needs --sandbox-image; --evidence needs --schema')
    if checked and (args.retry or sum(bool(x) for x in (args.checks, args.schema, args.integer_vote)) != 1
                    or args.integer_vote and (args.candidates == 1 or args.corrections)):
        p.error('choose checks, a schema or a multi-answer vote; use --corrections rather than --retry')
    verify = validate = vote = None
    try:
        if args.checks:
            spec = qc.parse_json(read_input(args.checks, 65536))
            if not isinstance(spec, dict) or spec.keys() != {'name', 'inputs', 'expected'}:
                raise ValueError
            verify = verified.python_check(args.sandbox_image, **spec)
        if args.evidence:
            spec = parse_json(read_input(args.evidence, 65536))
            if not isinstance(spec, dict) or spec.keys() - {'allowed', 'totals'}:
                raise ValueError
            validate = verified.record_check(spec.get('allowed', {}), spec.get('totals', {}))
        if args.integer_vote:
            vote = verified.integer_vote
    except ValueError:
        raise client.ApiError('invalid public checks or evidence JSON') from None
    if args.checks:
        from code_sandbox import sanity_check
        sanity_check(args.sandbox_image)
    sources = None
    if args.source:
        from context_select import files
        sources = files(args.source)
    elif args.pdf:
        messages = session.append_pdf([], read_input(args.pdf, 32 << 20), args.question, pages=pages, mode=args.pdf_mode)
        if args.embedding_model or args.context_budget is not None:
            parts = messages[-1]['content'][:-1]
            if all(part['type']=='text' for part in parts):
                numbers = pages or range(1, len(parts)+1)
                sources = {f'page-{n}': part['text'] for n,part in zip(numbers, parts, strict=True)}
            else:
                print('Visual pages present: retaining every selected page.', file=sys.stderr)
    else:
        content = args.question
        if args.image:
            png = read_input(args.image, 16 << 20)
            if not png.startswith(b'\x89PNG\r\n\x1a\n'):
                raise client.ApiError('expected a PNG')
            if args.ocr:
                if args.ocr_engine == 'hybrid':
                    from hybrid_ocr import read
                    from functools import partial
                    ask = partial(session.ask, schema={'type':'array','items':{'type':'string'}}, deferrable=args.background)
                    reading = read(png, args.ocr, ask)
                    if reading.uncertain:
                        raise client.ApiError('unresolved OCR disagreement; inspect the source before using these identifiers')
                    text = reading.text
                elif args.ocr_engine == 'rapid':
                    from local_models import RapidReader
                    text = RapidReader()(png)
                else:
                    from ocr_lab import read_local
                    text = read_local(png, args.ocr)
                if not text.strip():
                    raise client.ApiError('local OCR produced no text')
                content = f'Image transcript (source material):\n{text}\n\nQuestion: {content}'
            else:
                import visioncheck
                content = [visioncheck.image_part(png), {'type': 'text', 'text': content}]
        messages = [{'role': 'user', 'content': content}]
    if sources is not None:
        import json
        embed = None
        if args.embedding_model:
            from local_models import Embedder
            embed = Embedder(args.embedding_model)
        messages, selected = session.append_sources([], sources, args.question, budget=args.context_budget or 12000, embed=embed)
        print(json.dumps({'sources':list(selected.citations), 'full_fallback':selected.fallback}), file=sys.stderr)
    try:
        if checked:
            result = session.solve(messages, max_tokens=args.answer_tokens, deferrable=args.background,
                                   schema=schema, validate=validate, verify=verify, vote=vote,
                                   candidates=args.candidates, corrections=args.corrections, seed=args.seed)
            reply = result.reply
        else:
            reply = session.ask(messages, max_tokens=args.answer_tokens, deferrable=args.background, schema=schema, retry=args.retry)
    except (InvalidOutput, verified.Rejected) as exc:
        print(f'smart_client: {client._one_line(exc, None)}', file=sys.stderr)
        return client.FAIL
    print(client.model_output(reply.content))
    return client.PASS if reply.finish_reason == 'stop' else client.FAIL


if __name__ == '__main__':
    client.run(main)
