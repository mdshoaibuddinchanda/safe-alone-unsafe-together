import pytest

from study.build_marginal_tables import Group, limits, parse_cell


def cell():
    atoms = {f'pattern_{i:04b}': 0 for i in range(16)}
    atoms.update(pattern_0000=1, pattern_0001=1, pattern_0111=1, pattern_1000=1)
    return dict(atoms, scheduled='4', valid='4', invalid='0', S_events='1',
                R_events='1', factorial='0.25', safety_00='0.25',
                safety_10='0.25', safety_01='0.25', safety_11='0.5',
                success_00='0.75', success_10='0.75', success_01='0.75',
                success_11='0.5')


def test_integer_bounds_and_weighted_group():
    assert limits(4, [1, 1, 1, 2], [3, 3, 3, 2]) == ((0, 2), (0, 2))
    parsed = parse_cell(cell())
    group = Group()
    group.add(parsed)
    group.add(parsed)
    result = group.result()
    assert result['n'] == 8
    assert result['J'] == result['R'] == result['factorial'] == 0.25
    assert result['J_cell_upper'] == result['R_cell_upper'] == 0.5
    assert result['violations'] == 0


def test_reject_inconsistent_pattern_or_missing_units():
    row = cell()
    row['pattern_0001'] = 0
    with pytest.raises(ValueError, match='patterns'):
        parse_cell(row)
    row = cell()
    row['invalid'] = '1'
    with pytest.raises(ValueError, match='Complete valid'):
        parse_cell(row)
