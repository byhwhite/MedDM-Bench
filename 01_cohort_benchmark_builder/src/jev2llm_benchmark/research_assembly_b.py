"""Versioned offline assembly B; all eligible new items, minimal old coverage.

Separate from the original fixed policy. No APIs, source generation or relabeling.
Quality evidence integrity is not clinical adjudication. Exploratory plans without
quality holds cannot be built. All published outputs remain restricted research.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

from . import research_diagnostic_assembly as da
from . import quality_exclusions as qe

MARKER = 'research-assembly-b-restricted-v2'
LOCK_SHA256 = '3a62e235ffa6ea4cca43d14039fa74e8833d7d74c98f565e0a905c3f247e5871'
LOCK_PATH = Path(__file__).resolve().parents[2] / 'research/gates/ASSEMBLY_B_LOCK_20260929.md'
EXCEPTION_LOCK_PATH = Path(__file__).resolve().parents[2] / 'research/gates/ASSEMBLY_B_EXCEPTION_LOCK_20260929.md'
EXCEPTION_LOCK_SHA256 = '3779c394033394920813cff1507cee349ede90c67331e18e70d0322f3fe950d1'
ORDINARY_TARGET_OVERRIDES = ((('pancreatic', 'treatment_procedure'), 37),)


class AssemblyBFailure(ValueError):
    pass


def fail(code):
    raise AssemblyBFailure(code)


@dataclass(frozen=True)
class PolicyB:
    cells: tuple = da.Policy().cells
    ordinary_target: int = 43
    multi_minimum: int = 10
    prospective_count: int = 1174
    total_cap: int = 11740
    balance_minimum: int = 5
    ordinary_target_overrides: tuple = ORDINARY_TARGET_OVERRIDES

    def __post_init__(self):
        # The only approved exception is immutable, even for synthetic policies.
        if self.ordinary_target_overrides != ORDINARY_TARGET_OVERRIDES:
            fail('unapproved_target_override')


def _targets(parent, new, policy):
    counts = Counter(r.cell() for r in new)
    future = Counter(r.cell() for r in parent if da._future(r))
    overrides = dict(policy.ordinary_target_overrides)
    return {cell: (counts[cell] if cell[1] == 'diagnosis' else
                   max(policy.ordinary_target, counts[cell] + future[cell]) if cell[1]=='prognosis_outcome'
                   else overrides.get(cell, policy.ordinary_target))
            for cell in policy.cells}


def availability(parent, new, policy):
    targets = _targets(parent, new, policy)
    cells = []
    for cell in policy.cells:
        candidates = [r for r in parent + new if r.cell() == cell]
        multi = [r for r in new if r.cell() == cell and da._kind(r) == 'multiselect']
        upper = da._source_upper(candidates)
        cells.append({'organ': cell[0], 'task_type': cell[1], 'target': targets[cell],
                      'source_upper_bound': upper, 'additional_cell_lower_bound': max(0, targets[cell]-upper),
                      'all_new_count': sum(r.cell() == cell for r in new),
                      'multi_source_upper_bound': da._source_upper(multi),
                      'additional_multi_lower_bound': max(0, policy.multi_minimum-da._source_upper(multi))})
    return {'cells': cells, 'target_total': sum(targets.values()),
            'note': 'Necessary count bounds only; collisions and semantic balance can further prevent feasibility.'}


def select_rows(parent, new, policy, seed):
    """Pure deterministic sparse MILP. Non-default policy is only for unit tests."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix
    rows = sorted(parent + new, key=lambda r: (da.sa._rank(seed, r.item.item_id), r.item.item_id))
    ids = [r.item.item_id for r in rows]
    if len(ids) != len(set(ids)):
        fail('duplicate_item')
    new_ids = {r.item.item_id for r in new}
    old_ids = {r.item.item_id for r in parent}
    n = len(rows)
    if not n:
        return None, {'proven_infeasible': True, 'reason': 'empty_population'}
    targets = _targets(parent, new, policy)
    lb = [int(r.item.item_id in new_ids or da._future(r)) for r in rows]
    ub = [1] * n
    rr, cc, vv, lower, upper = [], [], [], [], []
    def constraint(terms, lo=-math.inf, hi=math.inf):
        for j, v in terms.items():
            if v:
                rr.append(len(lower)); cc.append(j); vv.append(v)
        lower.append(lo); upper.append(hi)
    cells, identities = defaultdict(list), defaultdict(list)
    for j, row in enumerate(rows):
        if row.cell() not in policy.cells:
            fail('unsupported_cell')
        cells[row.cell()].append(j)
        for k, identity in enumerate(row.keys()):
            identities[k, identity].append(j)
    for cell in policy.cells:
        js = cells[cell]
        constraint({j: 1 for j in js}, targets[cell], targets[cell])
        constraint({j: 1 for j in js if rows[j].item.item_id in new_ids and da._kind(rows[j]) == 'multiselect'}, lo=policy.multi_minimum)
        if cell[1] == 'diagnosis':
            constraint({j: 1 for j in js if rows[j].item.item_id in old_ids}, 0, 0)
    constraint({j: 1 for j in range(n)}, hi=policy.total_cap)
    constraint({j: 9 if da._future(r) else -1 for j, r in enumerate(rows)}, lo=0)
    constraint({j: 7 if r.item.item_id in new_ids and da._diagnostic(r) else -3 for j, r in enumerate(rows)}, lo=1)
    for js in identities.values():
        if len(js) > 1:
            constraint({j: 1 for j in js}, hi=1)
    # Preserve original comparable-group guard including retire-or-n>=5 rule.
    for labels in da._noul_groups(rows).values():
        js = list(labels); cap = len(js)
        if cap < policy.balance_minimum:
            continue
        active = len(ub); lb.append(0); ub.append(1)
        constraint({**{j: 1 for j in js}, active: -cap}, hi=policy.balance_minimum-1)
        constraint({**{j: 1 for j in js}, active: -policy.balance_minimum}, lo=0)
        if sum(rows[j].item.item_id in old_ids for j in js) >= policy.balance_minimum:
            constraint({**{j: 1 for j in js}, active: -cap}, hi=0)
        for label in set(labels.values()):
            constraint({**{j: 1 if labels[j] == label else -4 for j in js}, active: cap}, hi=cap)
    objective = np.zeros(len(ub)); objective[:n] = np.arange(1, n+1)
    matrix = coo_matrix((vv, (rr, cc)), shape=(len(lower), len(ub))).tocsc()
    result = milp(objective, integrality=np.ones(len(ub)), bounds=Bounds(lb, ub),
                  constraints=LinearConstraint(matrix, lower, upper), options={'mip_rel_gap': 0.0})
    if result.status == 2:
        return None, {'solver': 'scipy-highs-milp', 'proven_infeasible': True}
    if result.status != 0 or result.x is None or result.mip_gap is None or result.mip_gap > 1e-9:
        fail('integer_solver_unconfirmed')
    solution = np.rint(result.x).astype(int); actual = matrix @ solution
    if (np.max(np.abs(result.x-solution)) > 1e-5 or
            any(x < a or x > b for x, a, b in zip(actual, lower, upper)) or
            any(x < a or x > b for x, a, b in zip(solution, lb, ub))):
        fail('integer_solver_unconfirmed')
    return sorted([rows[j] for j in range(n) if solution[j]], key=lambda r:r.item.item_id), {
        'solver': 'scipy-highs-milp', 'proven_infeasible': False, 'seeded_objective': int(objective @ solution)}


def coverage(original_parent, eligible_parent, new, selected, policy):
    identity = da.rd._unique(selected)
    new_ids = {r.item.item_id for r in new}; old_ids = {r.item.item_id for r in original_parent}
    selected_ids = {r.item.item_id for r in selected}
    future = {r.item.item_id: r.lines for r in selected if da._future(r)}
    expected = {r.item.item_id:r.lines for r in original_parent if da._future(r)}
    counts = Counter(r.cell() for r in selected); target = _targets(eligible_parent,new,policy)
    multis = Counter(r.cell() for r in selected if r.item.item_id in new_ids and da._kind(r)=='multiselect')
    d = sum(da._diagnostic(r) and r.item.item_id in new_ids for r in selected)
    if (not new_ids <= selected_ids or not selected_ids <= new_ids | {r.item.item_id for r in eligible_parent}
            or future != expected or len(future) != policy.prospective_count
            or len(selected)>policy.total_cap or 10*len(future)<len(selected) or 10*d<=3*len(selected)
            or any(counts[c]!=target[c] or multis[c]<policy.multi_minimum for c in policy.cells)
            or any(r.cell()[1]=='diagnosis' and (r.item.item_id in old_ids or not da._diagnostic(r)) for r in selected)):
        fail('coverage_failed')
    for labels in da._noul_groups(selected).values():
        if len(labels)>=policy.balance_minimum and 5*max(Counter(labels.values()).values())>4*len(labels):
            fail('semantic_balance_failed')
    return {'selected_count':len(selected),'new_count':len(new_ids),
            'retained_old_nondiagnostic_count':len(selected)-len(new_ids),
            'report_linked_diagnostic_count':d,'prospective_count':len(future),
            'future_exact_bytes_preserved':True,'all_eligible_new_selected':True,
            'primitives':dict(sorted(Counter(da._kind(r) for r in selected).items())),
            'multi_whole_items':sum(multis.values()), **identity,
            'cells':[{'organ':c[0],'task_type':c[1],'count':counts[c],'multi_count':multis[c]} for c in sorted(policy.cells)]}


def _prepare(parent_dir, pool_dir, *, expected_pool_hashes, additional_pools=None,
             expected_parent_manifest_sha256=da.PARENT_SHA256, seed='assembly-b-20260929-v1',
             quarantine_json=None, quarantine_sha256=None,
             quality_exclusions_json=None, quality_exclusions_sha256=None, exploratory=False):
    if expected_parent_manifest_sha256 != da.PARENT_SHA256:
        fail('fixed_baseline_required')
    if not isinstance(seed,str) or not seed or len(seed)>200:
        fail('invalid_seed')
    if type(exploratory) is not bool:
        fail('invalid_exploratory_flag')
    if (quality_exclusions_json is None) != (quality_exclusions_sha256 is None):
        fail('quality_path_and_pin_required')
    if quality_exclusions_json is None and not exploratory:
        fail('quality_holds_required')
    if quarantine_json is None or quarantine_sha256 is None:
        fail('prior_quarantine_required')
    if hashlib.sha256(LOCK_PATH.read_bytes()).hexdigest()!=LOCK_SHA256:
        fail('policy_lock_mismatch')
    if hashlib.sha256(EXCEPTION_LOCK_PATH.read_bytes()).hexdigest()!=EXCEPTION_LOCK_SHA256:
        fail('exception_lock_mismatch')
    parent_path,pool_path=da.rd._path(parent_dir),da.rd._path(pool_dir)
    policy=PolicyB(); legacy=da.Policy()
    parent,pnames,phashes=da._parent(parent_path,expected_parent_manifest_sha256,legacy)
    specs=[(pool_path,expected_pool_hashes),*da.sa._additional_pool_specs(additional_pools,parent_path,pool_path)]
    inputs=[(parent_path,pnames,phashes)]
    # Code is commonly world-readable; data-only rd._hashes enforces 0600.
    # Bind code separately, with a direct byte hash and recheck around prepare/build.
    code=Path(__file__).resolve(); code_pin=hashlib.sha256(code.read_bytes()).hexdigest()
    dependency_pins={str(p.relative_to(code.parent)):hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted(code.parent.rglob('*.py')) if p.is_file()}
    pools=[]; poolpins={}; adapter=None
    for path,pins in specs:
        producer=da._pinned_producer(path,pins)
        if producer.MARKER!=da.POOL_V2_MARKER:
            fail('v2_pool_required')
        rows,names,hashes=da._pool(path,pins,parent,legacy,producer)
        if adapter is None: adapter=producer
        pools.append(rows);poolpins[str(path)]=hashes;inputs.append((path,names,hashes))
    _,quarantine,qa,qi=da._quarantine(pool_path,parent,pools[0],adapter,quarantine_json,quarantine_sha256)
    inputs+=qi
    pool=da._join_pools(pools)
    held=[{e[field] for e in qa} for field in ('source_key','source_cluster_id','public_cluster_id')]
    allowed=[r for r in pool if not any(k in held[j] for j,k in enumerate(r.keys()))]
    quarantine['primary_removed_candidate_count']=quarantine['removed_candidate_count']
    quarantine['removed_candidate_count']=len(pool)-len(allowed)
    quarantine['additional_removed_candidate_count']=quarantine['removed_candidate_count']-quarantine['primary_removed_candidate_count']
    qp,qn=parent,pool; quality=None; audit=[]
    if quality_exclusions_json is not None:
        binding=qe.make_population_binding(parent,pool,parent_hashes=phashes,pool_hashes=poolpins,
            protected_future_item_sha256=[hashlib.sha256(r.item.item_id.encode()).hexdigest() for r in parent if da._future(r)])
        qp,qn,quality,audit=qe.apply_quality_holds(parent,pool,quality_exclusions_json,quality_exclusions_sha256,
                                                binding,{'quarantine':quarantine['sha256']})
        qpath=da.rd._path(quality_exclusions_json)
        inputs.append((qpath.parent,{'quality':qpath.name},{'quality':quality_exclusions_sha256}))
    keep={r.item.item_id for r in qn};allowed=[r for r in allowed if r.item.item_id in keep]
    ep,en,excluded=da._eligible(qp,allowed)
    # Prognosis old rows serve only the immutable future contract, not extra retention.
    ep=[r for r in ep if r.cell()[1]!='prognosis_outcome' or da._future(r)]
    selected,diagnostics=select_rows(ep,en,policy,seed)
    report={'research_assembly_b_version':MARKER,'research_only':True,'release_ready':False,'release_policy':'restricted',
            'policy':asdict(policy),'policy_lock_sha256':LOCK_SHA256,'exception_lock_sha256':EXCEPTION_LOCK_SHA256,'implementation_sha256':code_pin,'code_dependencies':dependency_pins,'exploratory':exploratory,
            'parent_hashes':phashes,'pool_hashes':poolpins,'seed':seed,'quality_exclusions':quality,
            'quality_exclusions_sha256':quality_exclusions_sha256,'private_quality_audit':audit,
            'quarantine':quarantine,'private_quarantine_audit':qa,'private_eligibility_exclusions':excluded,
            'availability':availability(ep,en,policy),'feasible':selected is not None,'selection_diagnostics':diagnostics,
            'quality_semantics_proven':False,'clinical_review':False,
            'inputs':[{'path':str(p),'names':n,'hashes':h} for p,n,h in inputs]}
    shown=[];audits=[]
    if selected is not None:
        coverage(parent,ep,en,selected,policy)
        shown,audits,positions=da._presentation(selected,seed)
        report['coverage']=coverage(parent,ep,en,shown,policy)
        report['private_position_balance']=positions
        report['selected_item_ids_sha256']=da.base._ids_digest({r.item.item_id for r in shown})
        report['selected_exact_rows_sha256']=da.rd._digest([[hashlib.sha256(x).hexdigest() for x in r.lines] for r in shown])
        report['presentation_audit_sha256']=da.rd._digest(audits)
    else: report['reason']='selection_infeasible_no_quality_or_quota_relaxation'
    report['plan_sha256']=da.rd._digest(report)
    result=PreparedB(report,shown,audits,inputs);result.unchanged();return result


class PreparedB(da._Prepared):
    def unchanged(self):
        super().unchanged()
        if (hashlib.sha256(LOCK_PATH.read_bytes()).hexdigest()!=self.report['policy_lock_sha256']
                or hashlib.sha256(EXCEPTION_LOCK_PATH.read_bytes()).hexdigest()!=self.report['exception_lock_sha256']
                or hashlib.sha256(Path(__file__).read_bytes()).hexdigest()!=self.report['implementation_sha256']):
            fail('policy_or_code_changed')
        root=Path(__file__).parent
        current={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted(root.rglob('*.py')) if p.is_file()}
        if current!=self.report['code_dependencies']:
            fail('dependency_code_changed')


def plan_assembly_b(parent_dir, pool_dir, **kwargs):
    """Pinned B plan; quality artifact required unless exploratory=True."""
    return _prepare(parent_dir,pool_dir,**kwargs).report


def build_assembly_b(parent_dir,pool_dir,output_dir,*,expected_plan_sha256,**kwargs):
    """Build fresh restricted sibling after recomputing the exact approved plan."""
    if kwargs.get('exploratory',False) or kwargs.get('quality_exclusions_json') is None:
        fail('quality_holds_required_for_build')
    parent,output=da.rd._path(parent_dir),da.rd._path(output_dir)
    if (output.parent!=parent.parent or output.parent.name!='staging' or output.exists()
            or not output.name.startswith('research-assembly-b-') or not da.base._NAME.fullmatch(output.name)):
        fail('unsafe_output')
    prepared=_prepare(parent_dir,pool_dir,**kwargs)
    if not prepared.report['feasible']: fail('selection_infeasible')
    if prepared.report['plan_sha256']!=expected_plan_sha256: fail('plan_hash_mismatch')
    prepared.unchanged()
    temporary=Path(tempfile.mkdtemp(prefix='.research-assembly-b-',dir=output.parent))
    try:
        os.chmod(temporary,0o700);outputs={}
        def emit(role,name,raw,count):
            fd=os.open(temporary/name,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
            with os.fdopen(fd,'wb') as stream:stream.write(raw)
            outputs[role]={'filename':name,'sha256':hashlib.sha256(raw).hexdigest(),'count':count}
        for j,(role,name) in enumerate(da.OUTPUT_NAMES.items()):
            emit(role,name,gzip.compress(b''.join(r.lines[j] for r in prepared.rows),mtime=0),len(prepared.rows))
        mappings=[{'item_id':r.item.item_id,'source_key':r.keys()[0],'source_cluster_id':r.keys()[1],
                   'public_cluster_id':r.keys()[2],'triplet_sha256':[hashlib.sha256(x).hexdigest() for x in r.lines]} for r in prepared.rows]
        for role,name,values in [('presentation','private_presentation_audit.jsonl',prepared.audits),
                                 ('selected','private_selected.jsonl',mappings),
                                 ('quality','private_quality_audit.jsonl',prepared.report['private_quality_audit'])]:
            emit(role,name,b''.join((json.dumps(v,sort_keys=True,ensure_ascii=True)+'\n').encode() for v in values),len(values))
        manifest={**prepared.report,'outputs':outputs}
        fd=os.open(temporary/'assembly_manifest.json',os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,'w') as stream:json.dump(manifest,stream,sort_keys=True,ensure_ascii=True)
        prepared.unchanged();os.rename(temporary,output)
        return manifest
    finally:
        if temporary.exists():shutil.rmtree(temporary)
