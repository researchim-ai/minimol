"""Deterministic development selection within the original six-hour allowance."""
import math


def choose_followup(screen, state, total_seconds=21600):
    if state['status'] != 'completed' or screen.get('old_test_reused') is not False:
        raise ValueError('completed development screen required')
    remaining = total_seconds-float(state['elapsed_seconds'])
    choices = []
    for recipe, result in screen['comparisons'].items():
        if recipe not in {'positional_1m', 'positional_2m'}:
            raise ValueError('unexpected screen recipe')
        gain = result['relative_gain_vs_699k']
        if not math.isfinite(gain):
            raise ValueError('invalid gain')
        if result['promising_for_more_seeds']:
            wall = sum(a['elapsed_seconds'] for a in state['attempts'] if a['job'] == 'seed11_'+recipe)
            if wall <= 0 or not math.isfinite(wall):
                raise ValueError('verified training timing required')
            projected = 2*wall*1.2+180
            choices.append((gain, -result['parameters'], recipe, projected))
    if not choices:
        return {'status': 'NO_PROMISING_SIZE', 'remaining_seconds': remaining}
    # Select by development gain before applying the budget gate; no budget-based cherry picking.
    _, _, recipe, projected = max(choices)
    return {'status': 'PASS' if projected <= remaining else 'NO_GO_BUDGET',
        'recipe': recipe, 'projected_seconds': projected, 'remaining_seconds': remaining,
        'seeds': [23, 47], 'selection_scope': 'development_selected_size; seed11 is selection data',
        'old_test_reused': False}
