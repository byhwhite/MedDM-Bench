"""Project a paired typed item and verified full source into bounded review input.

No network or source lookup; the caller must resolve immutable source evidence.
No silent truncation, case substitution, or gold modifications. Item IDs and
source locators remain local, never in the outbound packet.

Trust boundary: rows MUST come from the pinned producer/baseline loaders, with
pairing, provenance, source family and cardinality already verified. Evidence
MUST come from quality_sources resolvers, not arbitrary object construction.
A whole report as s0 preserves full context but cited-unit membership does not
prove claim-specific span entailment. Narrower transport bounds yield explicit
unavailability, not model/clinical defects.
"""
from __future__ import annotations
from copy import deepcopy
import hashlib
import json
import re
from . import research_diagnostic_assembly as assembly
from .quality_sources import ResolvedEvidence
from .review import source_consistency as review


class PacketUnavailable(ValueError):
    pass


def build_review_packet(row, evidence: ResolvedEvidence):
    if (evidence.status != 'source_bound' or evidence.evidence_kind != 'full_source_bound_report'
            or not evidence.source_report or not evidence.source_artifact_sha256):
        raise PacketUnavailable('full_bound_source_unavailable')
    if (not isinstance(evidence.source_artifact_sha256, str)
            or re.fullmatch(r'[0-9a-f]{64}', evidence.source_artifact_sha256) is None):
        raise PacketUnavailable('invalid_source_artifact_pin')
    text = evidence.source_report
    if (hashlib.sha256(text.encode()).hexdigest() != evidence.content_sha256
            or evidence.content_sha256 != row.private.content_sha256):
        raise PacketUnavailable('source_content_binding_mismatch')
    item, gold, private = row.triple()
    if item.item_id != gold.item_id or item.item_id != private.item_id:
        raise PacketUnavailable('triplet_identity_mismatch')
    criteria=item.criteria.model_dump(mode='json')
    answer=gold.answer.model_dump(mode='json')
    kind=answer['kind']
    state=deepcopy(item.state)
    if kind=='multiselect':
        # Internal review uses a normalized name, not the Jev wire primitive.
        kind='multi'
        condition=criteria.get('condition')
        if condition != 'each_option_is_an_independent_claim':
            raise PacketUnavailable('unsupported_multi_contract')
        criteria={'kind':kind,'instructions':criteria['instructions']+
                  '\nEach option is an independent claim; judge support within the specified scope.',
                  'options':[{'id':o['id'],'label':o['label'],'description':o.get('description')}
                             for o in criteria['options']]}
        answer={'kind':kind,'option_ids':answer['correct_option_ids']}
    elif kind=='choice':
        criteria={'kind':kind,'instructions':criteria['instructions'],
                  'options':[{'id':o['id'],'label':o['label'],'description':o.get('description')}
                             for o in criteria['options']]}
        answer={'kind':kind,'option_id':answer['option_id'],
                'acceptable_option_ids':answer.get('acceptable_option_ids') or []}
    elif kind not in ('noul','score'):
        raise PacketUnavailable('unsupported_primitive')
    future=assembly._future(row)
    linked=assembly._diagnostic(row)
    # MIMIC source adapter currently unresolved, so this branch is ordinarily blocked.
    objective='prospective' if future else 'report_linked' if linked else 'retrospective'
    scope=('Use the early observation and prediction windows explicitly stated in public state and criteria; '
           'later outcome evidence is private review evidence only.' if future else
           'Use only the patient, episode and time scope explicitly stated in the question and criteria; '
           'do not replace an initial/considered status with a later final status.')
    semantics=('Report attribution, not independent clinical diagnostic sufficiency; a negative pairing '
               'does not imply disease absence.' if linked else
               'Apply the exact original question and criteria. For fact extraction, explicit answers in '
               'the public evidence are intended, not leakage. Do not infer a negative merely from silence.')
    if future: semantics='Compare the later observed label with private source evidence; absence of that outcome in early public state is intentional.'
    packet={'question':item.question,'state':state,'criteria':criteria,'answer':answer,
            'task_contract':{'primitive':kind,'objective':objective,'time_scope':scope,
                             'subject_scope':'The index patient and scoped clinical episode, not relatives or general discussion.',
                             'answer_semantics':semantics},
            'source_units':[{'id':'s0','text':text}]}
    try:
        frozen=review.freeze(packet)
        # Validate exact outbound bounds now, not after reserving an attempt.
        review.request(frozen)
    except review.ReviewError as exc:
        raise PacketUnavailable(str(exc)) from None
    binding={'item_sha256':hashlib.sha256(item.item_id.encode()).hexdigest(),
             'triplet_sha256':[hashlib.sha256(x).hexdigest() for x in row.lines],
             'source_content_sha256':evidence.content_sha256,
             'source_artifact_sha256':evidence.source_artifact_sha256,
             'packet_sha256':frozen.digest,'adapter_version':'quality-review-packet-v1'}
    digest=hashlib.sha256(json.dumps(binding,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return frozen,binding,digest
