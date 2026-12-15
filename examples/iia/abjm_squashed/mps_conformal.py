import sympy as sp

x, y, s, psi, phi = sp.symbols("x y s psi phi", real=True)
q = [x, y, psi, phi]
a = (y*y-x*x)/((x*x-1)*(s*s-x*x))
b = (y*y-x*x)/((y*y-1)*(y*y-s*s))
g = sp.diag(a, b, 0, 0)
for v, c in ((sp.Matrix([0, 0, 1, y*y]), a), (sp.Matrix([0, 0, 1, x*x]), b)):
    g += v * v.T / c
A = [0, 0, 1/(x+y), -x*y/(x+y)]
F = sp.Matrix(4,4,lambda i,j: sp.factor(sp.diff(A[j],q[i])-sp.diff(A[i],q[j])))
G = g/(x+y)**2
Ginv = G.inv().applyfunc(sp.factor)
gamma = [[[sp.factor(sum(Ginv[k,l]*(sp.diff(G[l,j],q[i])+sp.diff(G[l,i],q[j])-sp.diff(G[i,j],q[l]))/2 for l in range(4))) for j in range(4)] for i in range(4)] for k in range(4)]
for i in range(4):
    for j in range(4):
        for k in range(j+1,4):
            v = sp.factor(sp.diff(F[j,k],q[i])-sum(gamma[l][i][j]*F[l,k]+gamma[l][i][k]*F[j,l] for l in range(4)))
            assert v == 0, (i,j,k,v)
print("F is parallel for g4 / (x+y)^2, verified symbolically for arbitrary s.")
print("g4 norm of d(x+y):",sp.factor(1/a+1/b))
D=y*y-x*x
print("g4 Laplacian of x+y:",sp.factor((sp.diff(D/a,x)+sp.diff(D/b,y))/D))
gi = g.inv().applyfunc(sp.factor)
conn = [[[sp.factor(sum(gi[k,l]*(sp.diff(g[l,j],q[i])+sp.diff(g[l,i],q[j])-sp.diff(g[i,j],q[l]))/2 for l in range(4))) for j in range(4)] for i in range(4)] for k in range(4)]
v = sp.Matrix([1/(x+y),1/(x+y),0,0])
vm = (gi*v).applyfunc(sp.factor)
J = ((x+y)**2*gi*F).applyfunc(sp.factor)
H = sp.Matrix(4,4,lambda i,j: sp.factor(sp.diff(v[i],q[j])-sum(conn[k][i][j]*v[k] for k in range(4))))
Hm = (gi*H).applyfunc(sp.factor)
Jv = (J*vm).applyfunc(sp.factor)
for name, expr in [
    ("v²",(v.T*vm)[0]),
    ("trH",sp.trace(Hm)),
    ("vHv",(vm.T*H*vm)[0]),
    ("Jv H Jv",(Jv.T*H*Jv)[0]),
    ("v H Jv",(vm.T*H*Jv)[0]),
    ("tr(H²)",sp.trace(Hm*Hm)),
    ("tr(HJHJ)",sp.trace(Hm*J*Hm*J)),
]:
    print(name,sp.factor(expr))

assert (J*J+sp.eye(4)).applyfunc(sp.factor) == sp.zeros(4)

def integrate_weighted(expr, power):
    """Dimensionless bulk integral, normalized by Vol_ren(H4) in MPS coordinates."""
    z, a0 = sp.symbols("z a0", positive=True)
    f = (s*s-1)/(2*(x+y)**2)
    weighted = 3*(y*y-x*x)*f**power*expr/(s*(s*s-1))
    num, den = sp.fraction(sp.cancel(weighted.subs(y, z-x)))
    den_poly = sp.Poly(den,z)
    assert len(den_poly.terms()) == 1
    ((n,), den_coefficient), = den_poly.terms()
    total = 0
    for (m,j), coefficient in sp.Poly(num,x,z).terms():
        assert j < n-1
        for (k,), c in sp.Poly((a0-s)**m, a0).terms():
            exponent = j-n+1+k
            moment = (sp.log(2*s/(s+1)) if exponent == -1 else
                      ((2*s)**(exponent+1)-(s+1)**(exponent+1))/(exponent+1))
            total += coefficient*c*moment/(n-j-1)
    return sp.factor(total/den_coefficient)

v_sq=(v.T*vm)[0]
trH=sp.trace(Hm)
K=(vm.T*H*vm)[0]
L=sp.trace(Hm*Hm)
assert sp.factor(trH-2-v_sq) == 0
assert sp.factor((Jv.T*H*Jv)[0]-v_sq**2-K) == 0
assert sp.factor(sp.trace(Hm*J*Hm*J)-v_sq**2+L) == 0
grad_trH=sp.Matrix([sp.diff(trH,variable) for variable in q])
lap_trH=sum(sp.diff(D*gi[i,i]*grad_trH[i],q[i]) for i in range(2))/D
assert sp.factor((vm.T*grad_trH)[0]-2*K) == 0
assert sp.factor(lap_trH+6*v_sq-4*K-2*L) == 0
assert sp.factor((Jv.T*grad_trH)[0]) == 0
w=(s-1)**2/(4*s)
xi=(s-1)**2/(s+1)**2
for power, basis in [
    (2, {"1":sp.Integer(1)}),
    (4, {"1":sp.Integer(1), "v2":v_sq, "trH":trH,
         "v4":v_sq**2, "v2_trH":v_sq*trH, "vHv":(vm.T*H*vm)[0],
         "JvHJv":(Jv.T*H*Jv)[0], "trH_sq":trH**2,
         "trH2":sp.trace(Hm*Hm), "trHJHJ":sp.trace(Hm*J*Hm*J)}),
    (6, {"1":sp.Integer(1), "v2":v_sq, "trH":trH}),
    (8, {"1":sp.Integer(1)}),
]:
    for name, value in basis.items():
        result=integrate_weighted(sp.factor(value),power)
        low=power//2-1
        coefficient=sp.factor(result/(w*xi**low))
        if power==4:
            vals=[coefficient.subs(s,sp.Rational(j)) for j in (2,3)]
            roots=[xi.subs(s,sp.Rational(j)) for j in (2,3)]
            slope=(vals[1]-vals[0])/(roots[1]-roots[0])
            assert sp.factor(coefficient-vals[0]-slope*(xi-roots[0])) == 0
        else:
            assert not coefficient.has(s)
        print(power,name, result)
print("Verified the four available bulk functions: w, w*xi, w*xi**2, w*xi**3.")
