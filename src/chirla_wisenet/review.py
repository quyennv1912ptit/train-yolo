from .core import Stop, fingerprint


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def auto_plan(inventory, checks):
    plan = {}
    for v in inventory:
        name = v['video']
        check = checks[name]
        # Pinned release convention (documented in dataset_protocol), independently
        # corroborated by decoded bounds and representative overlays; never min-only.
        expected = {'chirla': 1, 'wisenet': 0}[v['source']]
        compatible = (check['state'] == 'STRUCTURAL_PASS' and check['bases'] == [expected]) or (
            v['source'] == 'wisenet' and check['state'] == 'BASE_AMBIGUOUS' and 0 in check['bases'])
        if not compatible or not check['files']:
            reason = check.get('reason') or f'Unresolved frame mapping: feasible {check["bases"]}; release convention {expected}'
            plan[name] = dict(include=False, reason=reason)
        else:
            plan[name] = dict(include=True, base=expected, video_sha256=check['video_sha256'], sampled_eval=True)
            if v['source'] == 'wisenet':
                plan[name].update(published_pdman=True, restored_base=check['state'] == 'BASE_AMBIGUOUS')
    return plan


def candidate_review(review, candidate_id, groups):
    """One explicit sampled QA per candidate; no sign-off on warnings by pair."""
    if isinstance(review, dict) and review.get('candidate_id') == candidate_id and review.get('leakage_found') is True:
        raise Stop('LEAKAGE_STOP', 'Reviewer identified actual leakage; no split change applied')
    if not (isinstance(review, dict) and review.get('candidate_id') == candidate_id and
            all(nonempty(review.get(k)) for k in ('reviewer', 'reviewed_at')) and
            review.get('leakage_found') is False and isinstance(review.get('groups'), dict) and
            set(review['groups']) == set(groups)):
        raise Stop('NEEDS_VISUAL_REVIEW', 'Review the candidate sheets and submit one visual_review.json bound to candidate_id')
    for group, result in review['groups'].items():
        if not isinstance(result, dict) or any(result.get(k) is not True for k in ('alignment', 'completeness')):
            raise Stop('BENCHMARK_QUALITY_BLOCKED', f'Sampled visual QA not passed for {group}; no lock produced')
    if review.get('serious_signals_checked') is not True:
        raise Stop('NEEDS_VISUAL_REVIEW', 'Check any serious signal examples listed in the candidate report')
    return fingerprint(review)
