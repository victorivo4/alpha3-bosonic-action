"""Certify the t^8 coefficient of the MPS C10 density, using affine CP3 coordinates."""
import json
import sys
from pathlib import Path
import time

from sympy import Matrix, Rational, Integer, eye, zeros

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sparse import (
    add, alpha3, beta1, beta2, coords, derivative, engine, im, re,
    tables, wedge, x, y,
)
from certify import verify_point


def prepare(q):
    q = Rational(q)
    p = Matrix([*re, *im])
    jp = Matrix([-value for value in im] + list(re))
    norm = 1 + p.dot(p)
    internal = eye(6) / norm - (p * p.T + jp * jp.T) / norm**2
    generator = Matrix([-im[0], -im[1], 0, re[0], re[1], 0])
    mu = (re[0] ** 2 + re[1] ** 2 + im[0] ** 2 + im[1] ** 2
          - re[2] ** 2 - im[2] ** 2 - 1) / norm
    theta = {(i + 4,): jp[i] / norm for i in range(6)}
    eta = {(i + 4,): jp[i] / norm * (1 if i % 3 < 2 else -1) for i in range(6)}
    point = {item: Integer(0) for item in (*re, *im)}
    point[re[0]] = q
    evaluate = lambda matrix: matrix.subs(point)

    # Use an oriented external Euclidean frame where the MPS Maxwell form
    # divided by its nonzero frame amplitude is dX0 dX1 + dX2 dX3.
    # Its Pfaffian is positive in the coordinate orientation, opposite
    # the orientation used for the uplift's anti-self-duality convention.
    potential = Matrix([0, x, 0, beta1])
    field = {(0, 1): Integer(1), (2, 3): Integer(1)}
    internal0 = evaluate(internal)
    generator0 = evaluate(generator)
    cross = internal0 * generator0
    metric = zeros(10, 10)
    metric[:4, :4] = eye(4) / 4 + generator0.dot(cross) * potential * potential.T
    metric[:4, 4:] = potential * cross.T
    metric[4:, :4] = cross * potential.T
    metric[4:, 4:] = internal0

    # In the local blowup around this point, the 4d Maxwell curvature,
    # d(theta_R), and the horizontal generator are frozen. The diagonal
    # metric at the origin keeps the connection's linear off-origin shear.
    c1 = add(
        {index: evaluate(value) for index, value in theta.items()},
        {(i,): evaluate(mu) * potential[i] / 2 for i in range(4)},
    )
    h_full = wedge(field, derivative({(10,): -mu / 4}))
    h = {index[:-1]: evaluate(value) for index, value in h_full.items()}
    f4 = add(
        wedge(field, {index: evaluate(value) for index, value in derivative(eta).items()}),
        wedge(h, c1),
        scale=[-Rational(1, 4), -1],
    )

    def convert(form):
        return {tuple(coords[i] for i in index): value
                for index, value in form.items() if value != 0}

    bg, _ = alpha3.as_background(dict(
        coordinates=coords, metric=metric, dilaton=0, C1=convert(c1), H=convert(h), F4=convert(f4)
    ))
    tabs, contractions = tables()
    point = engine.Point(bg, {}, tabs, contractions)
    assert all(not point.L[i][j] for i in range(10) for j in range(i))
    return point


def main():
    q = Rational(sys.argv[1])
    started = time.monotonic()
    evidence = {"q": str(q), "u": str((q*q - 1) / (q*q + 1))}
    n = verify_point(prepare(q), 0, evidence=evidence)
    print(json.dumps(dict(evidence, certificate_primes=n, seconds=round(time.monotonic() - started, 2))), flush=True)


if __name__ == "__main__":
    main()
