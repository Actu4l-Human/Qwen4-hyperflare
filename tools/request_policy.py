"""Opt-in request routing; no case IDs, expected answers or model calls enter the decision."""
import re

PROFILES = {'instant': (None, 0), 'light': ('low', 128), 'standard': ('low', 256), 'balanced': ('low', 512),
            'extended': ('high', 1024), 'reasoning': ('high', 2048), 'deep': ('high', 8192), 'maximum': ('xhigh', 16384)}
ROUTERS = ('auto', 'auto-v2', 'adaptive')

# Signals are instructions and structure, never language alone, benchmark IDs, answers or prior grades.
_MATH = re.compile(r'\$[^$\n]{1,500}\$|\\(?:frac|sum|sqrt|begin|log|binom)\b|'
                   r'\b(?:polynomial|permutation|probability|integral|residue|divisible|factorial|'
                   r'combinator|theorem|inequalit|prove\b|determinant|integer solutions?|'
                   r'уравнени|многочлен|остаток|целых чисел|вероятност|перестанов|докаж)', re.I)
_FILES = re.compile(r'[\w./-]+\.(?:py|js|ts|java|go|rs|zig|cpp|sh|rb|c|h|toml|yaml|json)\b', re.I)
_REPAIR = re.compile(r'\b(?:repair|fix|patch|refactor|debug|migrate|измен|исправ|почин|отлад)', re.I)
_MANY = re.compile(r'\b(?:multi[- ]file|(?:two|several|multiple|both) (?:files|modules)|'
                   r'(?:нескольк\w*|двух|оба|обоих) (?:файл|модул))', re.I)
_STEPS = re.compile(r'\b(?:then|after|before|retry|recover|first|step|subsequent|'
                  r'потом|затем|сначала|после|шаг|повтор)', re.I)


def resolve(policy, messages, *, tools=None, response_format=None):
    if policy in PROFILES:
        return policy
    if policy not in ROUTERS:
        raise ValueError('unknown reasoning policy')
    initial = select_profile(messages, tools=tools, response_format=response_format)
    if policy == 'auto':
        return initial
    adaptive = policy == 'adaptive'
    # Scan recent instructions, not bulk code, media bytes, tool output or the whole long history.
    for message in reversed(messages):
        if message['role'] != 'user':
            continue
        content = message.get('content') or ''
        if isinstance(content, list):
            if any(p.get('type') in ('file', 'image_url', 'video_url', 'input_image', 'input_file') for p in content):
                return 'balanced'
            content = '\n'.join(p.get('text', '') for p in content)
        text = content if len(content) <= 6000 else content[:3000] + '\n' + content[-3000:]
        if tools and (len(tools) > 1 and (_STEPS.search(text) or len(content) >= 300)
                      or any(m['role'] == 'tool' for m in messages)):
            return 'standard' if adaptive else 'balanced'
        if _REPAIR.search(text) and (_MANY.search(text) or len(set(_FILES.findall(text))) >= 2):
            return 'extended' if adaptive else 'balanced'
        if _MATH.search(text):
            return 'extended' if adaptive else 'balanced'
        if adaptive and initial == 'balanced' and len(content) < 12000:
            return 'standard'
        if adaptive and (_REPAIR.search(text) or re.search(r'\b(?:calculate|compute|evaluate|вычисл|посчита)', text, re.I)):
            return 'light'
        break
    return initial


def select_profile(messages, *, tools=None, response_format=None):
    """Balance structured extraction, media and substantial reading; avoid reasoning on ordinary tool traffic."""
    if response_format and response_format.get('type') in ('json_schema', 'json_object'):
        return 'balanced'
    chars = 0
    for message in reversed(messages):
        if message['role'] != 'user':
            continue
        content = message.get('content') or ''
        if isinstance(content, list):
            if any(part.get('type') in ('image_url', 'file', 'video_url', 'input_image', 'input_file') for part in content):
                return 'balanced'
            texts = (p.get('text', '') for p in content)
        else:
            texts = (content,)
        if not tools:
            for text in texts:
                chars += len(text)
                if chars >= 12000 or re.search(r'\bjson\b', text, re.I):
                    return 'balanced'
    return 'instant'


def reasoning(profile, answer_tokens, *, reserve=0):
    """Map an answer allowance to the wire. With --thinking-reserve, never add the same tokens twice."""
    effort, budget = PROFILES[profile]
    if answer_tokens <= 0 or reserve < 0 or (reserve and budget and reserve < budget + 1):
        raise ValueError('need a positive answer allowance and reserve room for the reasoning close')
    settings = {'thinking': bool(budget), 'max_tokens': answer_tokens if reserve else answer_tokens + budget}
    if budget:
        settings.update(reasoning_effort=effort, thinking_budget=budget)
    return settings
