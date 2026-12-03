#!/usr/bin/env python3
import argparse
import base64
import copy
import email.utils
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

MODEL = 'jev-1.14.0'
ENDPOINT = 'https://api.typesafe.ai/v1/systemone'
ARMS = ('direct', 'guided_single', 'workflow')
MAX_ATTEMPTS = 5
EXTRA = 'jev_workflow_context'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()


def load(data):
    def pairs(items):
        result = {}
        for k, v in items:
            if k in result:
                raise ValueError('duplicate_json_key')
            result[k] = v
        return result
    return json.loads(data, object_pairs_hook=pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite_json')))


def number(v):
    return type(v) in (int, float) and math.isfinite(v)


def probability(v):
    if not number(v) or not 0 <= v <= 1:
        raise ValueError('invalid_probability')
    return v


def safe_file(root, rel):
    p = Path(rel)
    if p.is_absolute() or not p.parts or '..' in p.parts or '\\' in rel:
        raise ValueError('unsafe_path')
    target = root / p
    if any((root / Path(*p.parts[:i])).is_symlink() for i in range(1, len(p.parts) + 1)):
        raise ValueError('symlink_refused')
    if not target.is_file() or not target.resolve().is_relative_to(root):
        raise ValueError('missing_file')
    return target


def fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def durable(path, data):
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fsync_dir(path.parent)


def validate_question(q):
    if not isinstance(q, dict) or q.get('type') not in ('noul', 'choice', 'score'):
        raise ValueError('invalid_question')
    instructions = q.get('instructions')
    if not isinstance(instructions, (str, dict)) or not instructions or 'criteria' not in q:
        raise ValueError('missing_question_fields')
    if isinstance(instructions, dict) and not isinstance(instructions.get('evidence_reference'), str):
        raise ValueError('missing_evidence_reference')
    c = q['criteria']
    if q['type'] in ('noul', 'choice'):
        if not isinstance(c, dict) or not c or (q['type'] == 'noul' and set(c) != {'true', 'false'}):
            raise ValueError('invalid_criteria')
    else:
        if not isinstance(c, list) or not c or any(not isinstance(x, dict) or not number(x.get('value')) for x in c):
            raise ValueError('invalid_score_criteria')
        if len({x['value'] for x in c}) != len(c):
            raise ValueError('duplicate_score_level')


def score_validation(score, probabilities):
    size = len(probabilities)
    values = [probabilities[str(i)] for i in range(size)]
    if not number(score) or not 0 <= score <= size - 1:
        raise ValueError('score_range')
    total = sum(values)
    mean = sum(i * value for i, value in enumerate(values))
    if abs(total - 1) <= 1e-5 and abs(score - mean) <= 1e-5:
        return 'exact'
    if total <= 0 or any(abs(value * 100 - round(value * 100)) >= 1e-7 for value in [score, *values]):
        raise ValueError('score_rounding_invalid')
    lower = [max(0., value - .005) for value in values]
    upper = [min(1., value + .005) for value in values]
    if sum(lower) > 1 + 1e-9 or sum(upper) < 1 - 1e-9:
        raise ValueError('score_simplex_infeasible')
    def extreme(reverse):
        feasible = lower.copy()
        remaining = 1 - sum(feasible)
        for i in sorted(range(size), reverse=reverse):
            extra = min(max(remaining, 0.), upper[i] - feasible[i])
            feasible[i] += extra
            remaining -= extra
        return sum(i * value for i, value in enumerate(feasible))
    if extreme(False) > score + .005 + 1e-9 or extreme(True) < score - .005 - 1e-9:
        raise ValueError('score_expectation')
    return 'feasible_two_decimal_rounding_raw_preserved'


def parse(raw, questions):
    obj = load(raw)
    if not isinstance(obj, dict) or obj.get('model') != MODEL:
        raise ValueError('model_mismatch')
    answers = obj.get('answers')
    if not isinstance(answers, dict) or set(answers) != set(questions):
        raise ValueError('answer_keys_mismatch')
    for name, q in questions.items():
        a = answers[name]
        typ = q['type']
        if not isinstance(a, dict) or a.get('type') != typ:
            raise ValueError('answer_type_mismatch')
        allowed = {'type', 'confidence', 'legend', 'noul'} if typ == 'noul' else {'type', 'confidence', 'legend', typ, 'probabilities'}
        if set(a) - allowed:
            raise ValueError('unexpected_answer_fields')
        if a.get('confidence') is not None:
            probability(a['confidence'])
        if typ == 'noul':
            probability(a.get('noul'))
            continue
        p = a.get('probabilities')
        keys = set(q['criteria']) if typ == 'choice' else {str(i) for i in range(len(q['criteria']))}
        if not isinstance(p, dict) or set(p) != keys:
            raise ValueError('probability_keys_mismatch')
        for v in p.values():
            probability(v)
        if typ == 'choice':
            if abs(sum(p.values()) - 1) > 1e-5:
                raise ValueError('probability_sum')
            if not isinstance(a.get('choice'), str) or a['choice'] not in p or p[a['choice']] < max(p.values()) - 1e-8:
                raise ValueError('choice_argmax')
        else:
            score_validation(a.get('score'), p)
    return answers, obj.get('usage')


def extend_evidence(question, paths):
    q = copy.deepcopy(question)
    instructions = q['instructions']
    extra = ', '.join('`' + p + '`' for p in paths)
    if isinstance(instructions, dict):
        reference = instructions['evidence_reference'].rstrip()
        if not reference.endswith('.'):
            raise ValueError('unexpected_evidence_reference_format')
        instructions['evidence_reference'] = reference[:-1] + ', ' + extra + '.'
    else:
        q['instructions'] = instructions + '\nAdditional evidence/context: ' + extra + '.'
    return q


def noul(text):
    return {'type': 'noul', 'instructions': text, 'criteria': {'true': text, 'false': 'The stated proposition is not satisfied.'}}


def validate_package(package):
    root = Path(package).resolve()
    data = safe_file(root, 'manifest.json').read_bytes()
    manifest = load(data)
    if not manifest.get('version') or manifest.get('model') != MODEL or manifest.get('endpoint') != ENDPOINT:
        raise ValueError('manifest_contract')
    files = manifest['files']
    if not {'units.jsonl', 'task_templates.json'} <= files.keys():
        raise ValueError('missing_manifest_inputs')
    for rel, meta in files.items():
        b = safe_file(root, rel).read_bytes()
        if digest(b) != meta['sha256'] or len(b) != meta['size_bytes']:
            raise ValueError('manifest_hash_mismatch')
    units = [load(line) for line in safe_file(root, 'units.jsonl').read_bytes().splitlines() if line.strip()]
    templates = load(safe_file(root, 'task_templates.json').read_bytes())
    seen = set()
    for u in units:
        if set(u) != {'unit_id', 'task', 'state', 'question', 'assets'} or not isinstance(u['unit_id'], str) or u['unit_id'] in seen:
            raise ValueError('unit_contract_or_duplicate')
        seen.add(u['unit_id'])
        if not isinstance(u['state'], dict) or EXTRA in u['state'] or 'task_guidance' in u['state']:
            raise ValueError('state_collision')
        validate_question(u['question'])
        if u['task'] not in templates or not isinstance(u['assets'], dict):
            raise ValueError('missing_template_or_assets')
        for rel in u['assets'].values():
            if rel not in files:
                raise ValueError('asset_not_manifested')
            safe_file(root, rel)
    if not units or set(templates) != {u['task'] for u in units}:
        raise ValueError('template_task_coverage')
    for t in templates.values():
        if any(not isinstance(t.get(k), str) or not t[k] for k in ('task_scope', 'review_focus')) or not isinstance(t.get('notes'), list) or any(not isinstance(x, str) for x in t['notes']):
            raise ValueError('invalid_guidance')
        for branch in ('image_claims', 'text_claims'):
            claims = t.get(branch)
            if not isinstance(claims, list) or not claims:
                raise ValueError('empty_claims')
            ids = []
            for c in claims:
                if set(c) != {'id', 'text'} or not isinstance(c['id'], str) or not re.fullmatch(r'[A-Za-z0-9_-]+', c['id']) or not isinstance(c['text'], str) or not c['text']:
                    raise ValueError('invalid_claim')
                ids.append(c['id'])
            if len(set(ids)) != len(ids):
                raise ValueError('duplicate_claim')
    return manifest, digest(data), units, templates


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, 'redirect_refused', headers, fp)


def retry_delay(headers, attempt):
    value = next((v for k, v in headers.items() if k.lower() == 'retry-after'), None)
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        try:
            seconds = email.utils.parsedate_to_datetime(value).timestamp() - time.time()
        except (TypeError, ValueError, OverflowError):
            seconds = 0
    return max(2 ** attempt, seconds if math.isfinite(seconds) else 0)


class Runner:
    def __init__(self, package, work, transport=None, key=None):
        self.pkg = Path(package).resolve()
        self.manifest, self.manifest_hash, self.units, self.templates = validate_package(self.pkg)
        self.work = Path(work).absolute()
        if self.work.is_symlink():
            raise ValueError('work_symlink')
        self.work.mkdir(parents=True, exist_ok=True)
        self.work = self.work.resolve()
        if any(p.is_symlink() for p in self.work.rglob('*')):
            raise ValueError('work_symlink')
        self.work_lock = open(self.work / '.runner.lock', 'a+b')
        try:
            fcntl.flock(self.work_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            binding = encode({'manifest': self.manifest_hash, 'runner': digest(Path(__file__).read_bytes()), 'model': MODEL})
            bp = self.work / 'binding.json'
            if bp.exists():
                if bp.read_bytes() != binding:
                    raise ValueError('work_binding_changed')
            else:
                if any(p.name != '.runner.lock' for p in self.work.iterdir()):
                    raise ValueError('unbound_work')
                durable(bp, binding)
            (self.work / 'raw').mkdir(exist_ok=True)
            fsync_dir(self.work)
            self.db = sqlite3.connect(self.work / 'ledger.sqlite3', isolation_level=None, check_same_thread=False)
            self.db.row_factory = sqlite3.Row
            self.db.execute('PRAGMA journal_mode=DELETE')
            self.db.execute('PRAGMA synchronous=FULL')
            self.db.executescript('''
                CREATE TABLE IF NOT EXISTS calls (
                  job TEXT, step TEXT, attempt INTEGER, status TEXT, request_sha TEXT,
                  answers TEXT, usage TEXT, http INTEGER, error TEXT, started REAL, finished REAL,
                  PRIMARY KEY(job,step,attempt));
                CREATE TABLE IF NOT EXISTS jobs (job TEXT PRIMARY KEY, unit TEXT, arm TEXT);
                CREATE TABLE IF NOT EXISTS control (key TEXT PRIMARY KEY, value TEXT);
            ''')
            self.lock = threading.RLock()
            self.stop = threading.Event()
            self.transport = transport or self.http_post
            self.key = key
            if self.db.execute("SELECT 1 FROM control WHERE key='halt'").fetchone():
                self.stop.set()
            self.recover()
        except BaseException:
            if hasattr(self, 'db'):
                self.db.close()
            self.work_lock.close()
            raise

    def close(self):
        self.db.close()
        self.work_lock.close()

    def halt(self, reason):
        with self.lock:
            self.stop.set()
            self.db.execute("INSERT OR IGNORE INTO control VALUES('halt',?)", (reason,))

    def http_post(self, body):
        if not self.key:
            raise ValueError('missing_key')
        req = urllib.request.Request(ENDPOINT, data=body, method='POST', headers={
            'Authorization': 'Bearer ' + self.key, 'Content-Type': 'application/json',
            'Accept': 'application/json', 'TypeSafe-Danger-Zone-Images': 'true'})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        try:
            with opener.open(req, timeout=180) as r:
                return r.status, r.read(), dict(r.headers)
        except urllib.error.HTTPError as e:
            return e.code, e.read(), dict(e.headers or {})

    def body(self, state, questions, assets):
        payload = {'model': MODEL, 'state': state, 'questions': questions}
        if assets:
            payload['assets'] = {}
            for uid, rel in assets.items():
                b = safe_file(self.pkg, rel).read_bytes()
                m = self.manifest['files'][rel]
                if digest(b) != m['sha256'] or len(b) != m['size_bytes']:
                    raise ValueError('asset_changed')
                payload['assets'][uid] = {'type': 'image', 'format': 'jpeg', 'data_base64': base64.b64encode(b).decode()}
        return encode(payload)

    def prefix(self, job, step, attempt):
        return self.work / 'raw' / (job + '_' + step + '_' + str(attempt))

    def successful(self, job, step):
        with self.lock:
            row = self.db.execute("SELECT answers FROM calls WHERE job=? AND step=? AND status='ok' ORDER BY attempt LIMIT 1", (job, step)).fetchone()
        return load(row['answers']) if row else None

    def settle(self, row, meta, raw, wire):
        status, error, answers, usage = 'failed', None, None, None
        http = meta['http']
        if meta.get('credential_leak'):
            error = 'credential_leak'
            self.halt(error)
        elif meta.get('transport_error'):
            status, error = 'unknown', meta['transport_error']
        else:
            try:
                obj = load(raw)
                usage = obj.get('usage') if isinstance(obj, dict) else None
                failure = obj.get('error') if isinstance(obj, dict) else None
                code = failure.get('code') if isinstance(failure, dict) else failure
                if isinstance(code, str) and code.lower() in {
                    'invalid_api_key', 'authentication_error', 'unauthorized', 'insufficient_quota',
                    'quota_exceeded', 'billing_error', 'policy_violation', 'content_policy_violation',
                    'invalid_request', 'invalid_request_error', 'permission_denied'}:
                    self.halt('service_' + code.lower())
                    error = 'hard_service_error'
            except (ValueError, UnicodeError):
                pass
            if http == 200 and error is None:
                try:
                    answers, usage = parse(raw, load(wire)['questions'])
                    status = 'ok'
                except (ValueError, TypeError, KeyError, UnicodeError):
                    error = 'invalid_response'
            elif error is None:
                error = 'http_' + str(http)
            if http is not None and (300 <= http < 500 and http not in (408, 429)):
                self.halt(error)
        with self.lock:
            self.db.execute('UPDATE calls SET status=?,answers=?,usage=?,http=?,error=?,finished=? WHERE job=? AND step=? AND attempt=? AND status=\'reserved\'',
                            (status, encode(answers).decode() if answers is not None else None, encode(usage).decode(), http, error, meta['finished'], row['job'], row['step'], row['attempt']))
        return status

    def recover(self):
        for row in self.db.execute("SELECT * FROM calls WHERE status='reserved'").fetchall():
            p = self.prefix(row['job'], row['step'], row['attempt'])
            try:
                wire = p.with_suffix('.wire').read_bytes()
                raw = p.with_suffix('.body').read_bytes()
                meta = load(p.with_suffix('.http').read_bytes())
            except OSError:
                self.db.execute("UPDATE calls SET status='unknown',error='interrupted_missing_receipt' WHERE job=? AND step=? AND attempt=?", (row['job'], row['step'], row['attempt']))
            else:
                if digest(wire) != row['request_sha'] or digest(raw) != meta['stored_sha256']:
                    raise ValueError('recovery_hash')
                self.settle(row, meta, raw, wire)

    def redact(self, raw):
        cleaned = raw
        if self.key:
            cleaned = cleaned.replace(self.key.encode(), b'[REDACTED]')
            escaped = json.dumps(self.key)[1:-1].encode()
            cleaned = cleaned.replace(escaped, b'[REDACTED]')
        cleaned = re.sub(rb'(?i)Bearer\s+[A-Za-z0-9._~+/-]+=*', b'Bearer [REDACTED]', cleaned)
        cleaned = re.sub(rb'(?i)("(?:api_key|authorization|access_token|secret)"\s*:\s*")[^"]*(")', rb'\1[REDACTED]\2', cleaned)
        return cleaned, cleaned != raw

    def step(self, job, name, state, questions, assets):
        previous = self.successful(job, name)
        if previous is not None:
            return previous
        wire = self.body(state, questions, assets)
        with self.lock:
            used = self.db.execute('SELECT COUNT(*) FROM calls WHERE job=? AND step=?', (job, name)).fetchone()[0]
        for attempt in range(used + 1, MAX_ATTEMPTS + 1):
            with self.lock:
                if self.stop.is_set():
                    return None
                if digest(safe_file(self.pkg, 'manifest.json').read_bytes()) != self.manifest_hash:
                    self.halt('manifest_changed')
                    return None
                p = self.prefix(job, name, attempt)
                # Wire is durable before reserving; reservation precedes the one POST.
                durable(p.with_suffix('.wire'), wire)
                started = time.time()
                self.db.execute("INSERT INTO calls(job,step,attempt,status,request_sha,started) VALUES(?,?,?,'reserved',?,?)", (job, name, attempt, digest(wire), started))
            http, raw, headers, error = None, b'', {}, None
            try:
                http, raw, headers = self.transport(wire)
            except Exception as e:
                error = 'transport_' + type(e).__name__
            finished = time.time()
            cleaned, leak = self.redact(raw)
            safe_headers = {k.lower(): str(v) for k, v in headers.items() if k.lower() in ('retry-after', 'content-type', 'content-length', 'date')}
            header_bytes, header_leak = self.redact(encode(safe_headers))
            safe_headers = load(header_bytes)
            leak = leak or header_leak
            meta = {'http': http, 'headers': safe_headers, 'transport_error': error,
                    'credential_leak': leak, 'original_sha256': digest(raw), 'stored_sha256': digest(cleaned), 'finished': finished}
            # A committed body always has its already-durable receipt metadata.
            durable(p.with_suffix('.http'), encode(meta))
            durable(p.with_suffix('.body'), cleaned)
            result = self.settle({'job': job, 'step': name, 'attempt': attempt}, meta, cleaned, wire)
            if result == 'ok':
                return self.successful(job, name)
            if self.stop.is_set():
                return None
            if attempt < MAX_ATTEMPTS:
                self.stop.wait(retry_delay(headers, attempt) if http in (429, 529) else min(30, 2 ** attempt))
        return None

    @staticmethod
    def job_id(unit, arm):
        return digest(encode([unit['unit_id'], arm]))

    def guidance(self, template):
        return {k: template[k] for k in ('task_scope', 'review_focus', 'notes')}

    def run_job(self, unit, arm):
        job = self.job_id(unit, arm)
        t = self.templates[unit['task']]
        state = copy.deepcopy(unit['state'])
        assets = unit['assets']
        summary = {'notice': 'All preceding predictions are model conjectures, not ground truth. They may be wrong; do not force agreement.',
                   'task_scope': t['task_scope'], 'original_question': copy.deepcopy(unit['question'])}
        if arm == 'workflow':
            image_state = {'chest_radiograph_images': state.get('chest_radiograph_images', []), 'task_scope': t['task_scope'],
                           'original_question': copy.deepcopy(unit['question'])}
            text_state = {k: v for k, v in state.items() if k != 'chest_radiograph_images'}
            text_state[EXTRA] = {'task_scope': t['task_scope'], 'original_question': copy.deepcopy(unit['question'])}
            claims = {}
            for branch, branch_state, branch_assets in [('image', image_state, assets), ('text', text_state, {})]:
                questions = {c['id']: noul(c['text']) for c in t[branch + '_claims']}
                predictions = self.step(job, branch, branch_state, questions, branch_assets)
                if predictions is None:
                    return
                summary[branch] = {'claims': t[branch + '_claims'], 'predictions': predictions}
                claims.update({branch + '__' + c['id']: noul(c['text']) for c in t[branch + '_claims']})
            audit_state = copy.deepcopy(state)
            audit_state[EXTRA] = copy.deepcopy(summary)
            audit = self.step(job, 'audit', audit_state, {
                'needs_review': noul('Further review is needed because evidence is uncertain, conflicting, or missing.'),
                'evidence_conflict': noul('There is an actual contradiction in evidence. Complementary information from different modalities is not a contradiction.')}, assets)
            if audit is None:
                return
            summary['audit'] = audit
            if audit['needs_review']['noul'] >= .5:
                review_state = copy.deepcopy(state)
                review_state[EXTRA] = {**summary, 'review_focus': t['review_focus']}
                review = self.step(job, 'review', review_state, claims, assets)
                if review is None:
                    return
                summary['review'] = review
            state[EXTRA] = summary
        q = copy.deepcopy(unit['question'])
        paths = []
        if arm != 'direct':
            state['task_guidance'] = self.guidance(t)
            paths.append('state.task_guidance')
        if arm == 'workflow':
            paths.append('state.' + EXTRA)
        if paths:
            q = extend_evidence(q, paths)
        questions = {'answer': q}
        if arm == 'workflow':
            questions['evidence_sufficient'] = noul('The available evidence is sufficient to answer the original question reliably. Evaluate independently of answer; still provide answer even if evidence is insufficient.')
        self.step(job, 'final', state, questions, assets)

    def probe_units(self):
        first = {}
        for unit in self.units:
            first.setdefault(unit['task'], unit)
        return list(first.values())

    def run(self, mode='probe', workers=4, execute=False):
        if mode not in ('probe', 'bulk') or not 1 <= workers <= 32:
            raise ValueError('invalid_mode_or_workers')
        selected = self.probe_units() if mode == 'probe' else self.units
        if mode == 'bulk' and any(self.successful(self.job_id(u, a), 'final') is None for u in self.probe_units() for a in ARMS):
            raise ValueError('probe_required_in_same_work')
        for u in selected:
            for a in ARMS:
                self.db.execute('INSERT OR IGNORE INTO jobs VALUES(?,?,?)', (self.job_id(u, a), u['unit_id'], a))
        if not execute:
            self.export()
            return {'dryrun': True, 'units': len(selected), 'jobs': len(selected) * 3, 'tasks': len(self.templates)}
        if self.transport == self.http_post and not self.key:
            self.key = os.environ.get('TYPESAFE_API_KEY')
            if not self.key:
                raise ValueError('missing_TYPESAFE_API_KEY')
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(self.run_job, u, a) for u in selected for a in ARMS]
                for future in futures:
                    try:
                        future.result()
                    except BaseException:
                        self.stop.set()
                        raise
        finally:
            self.export()
        complete = sum(self.successful(self.job_id(u, a), 'final') is not None for u in selected for a in ARMS)
        return {'dryrun': False, 'halted': self.stop.is_set(), 'complete': complete,
                'incomplete': len(selected) * len(ARMS) - complete}

    def export(self):
        results, failures = [], []
        units = {u['unit_id']: u for u in self.units}
        with self.lock:
            for job in self.db.execute('SELECT * FROM jobs ORDER BY unit,arm').fetchall():
                rows = [dict(r) for r in self.db.execute('SELECT * FROM calls WHERE job=? ORDER BY started,attempt', (job['job'],))]
                steps = {}
                for row in rows:
                    if row['status'] == 'ok':
                        steps.setdefault(row['step'], load(row['answers']))
                final = steps.get('final', {})
                sufficient = final.get('evidence_sufficient', {}).get('noul')
                usage = {}
                for field in ('input_tokens', 'output_tokens'):
                    values = []
                    for row in rows:
                        obj = load(row['usage']) if row['usage'] else None
                        v = obj.get(field) if isinstance(obj, dict) else None
                        values.append(v if type(v) is int and v >= 0 else None)
                    known = [v for v in values if v is not None]
                    usage[field] = {'known_sum': sum(known) if known else None, 'known': len(known), 'missing': len(values) - len(known)}
                latency = [r['finished'] - r['started'] for r in rows if r['finished'] is not None]
                result = {'unit_id': job['unit'], 'arm': job['arm'], 'steps': steps, 'answer': final.get('answer'),
                          'evidence_sufficient': sufficient, 'abstained': sufficient < .5 if sufficient is not None else None,
                          'usage': usage, 'latency': {'known_seconds': sum(latency) if latency else None, 'missing': len(rows) - len(latency)},
                          'attempts': rows, 'complete': 'final' in steps}
                q = units[job['unit']]['question']
                if 'answer' in final and q['type'] == 'score':
                    probs = final['answer']['probabilities']
                    result['score_mapping'] = {'probabilities': {str(c['value']): probs[str(i)] for i, c in enumerate(q['criteria'])},
                                               'expected_value': sum(c['value'] * probs[str(i)] for i, c in enumerate(q['criteria'])) if abs(sum(probs.values())-1)<=1e-5 else None,
                                               'validation': score_validation(final['answer']['score'], probs),
                                               'normalization_applied': False,
                                               'raw_wire_score': final['answer']['score']}
                results.append(result)
                if not result['complete']:
                    failures.append({'unit_id': job['unit'], 'arm': job['arm'], 'reason': 'not_executed' if not rows else 'incomplete', 'attempts': rows})
            durable(self.work / 'results.jsonl', b''.join(encode(r) + b'\n' for r in results))
            durable(self.work / 'failures.jsonl', b''.join(encode(r) + b'\n' for r in failures))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--package', required=True)
    p.add_argument('--work', required=True)
    p.add_argument('--mode', choices=('probe', 'bulk'), default='probe')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--execute', action='store_true')
    args = p.parse_args(argv)
    runner = Runner(args.package, args.work)
    try:
        result = runner.run(args.mode, args.workers, args.execute)
        print(json.dumps(result))
        return 1 if result.get('halted') or result.get('incomplete', 0) else 0
    finally:
        runner.close()


if __name__ == '__main__':
    raise SystemExit(main())
