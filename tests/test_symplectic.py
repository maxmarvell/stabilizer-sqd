"""Symplectic / GF(2) primitives."""
from stabilizer_sqd.symplectic import (
    all_commute,
    anticommutes,
    gf2_rank,
    is_independent,
    try_add_generator,
)


# Single-qubit Paulis on n=1, layout [x | z]:
# I=0b00, X=0b01, Z=0b10, Y=0b11
N1 = 1
I, X, Z, Y = 0b00, 0b01, 0b10, 0b11

# Two-qubit Paulis on n=2, layout [x_0 x_1 | z_0 z_1]:
# XX=0b0011, ZZ=0b1100, YY=0b1111, XZ=0b1001, ZX=0b0110
N2 = 2
XX, ZZ, YY, XZ, ZX = 0b0011, 0b1100, 0b1111, 0b1001, 0b0110


def test_x_z_anticommute():
    assert anticommutes(X, Z, N1)


def test_x_x_commute():
    assert not anticommutes(X, X, N1)


def test_y_x_anticommute():
    assert anticommutes(Y, X, N1)


def test_y_y_commute_with_self():
    assert not anticommutes(Y, Y, N1)


def test_xx_zz_commute():
    assert not anticommutes(XX, ZZ, N2)


def test_xz_zx_commute():
    # Even number of anticommuting qubit pairs.
    assert not anticommutes(XZ, ZX, N2)


def test_yy_dependent_on_xx_zz():
    # YY = XX ^ ZZ
    assert not is_independent([XX, ZZ], YY, N2)


def test_xz_independent_of_xx_zz():
    assert is_independent([XX, ZZ], XZ, N2)


def test_try_add_generator_accepts_independent_commuting():
    gens: list[int] = []
    assert try_add_generator(gens, XX, N2)
    assert try_add_generator(gens, ZZ, N2)
    assert all_commute(gens, N2)
    assert gf2_rank(gens, 2 * N2) == 2


def test_try_add_generator_rejects_duplicate():
    gens = [XX]
    assert not try_add_generator(gens, XX, N2)
    assert len(gens) == 1


def test_rank_of_xx_zz_yy_is_two():
    assert gf2_rank([XX, ZZ, YY], 2 * N2) == 2


def test_rank_of_empty_is_zero():
    assert gf2_rank([], 2 * N2) == 0
