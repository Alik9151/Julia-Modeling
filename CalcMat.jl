using Symbolics
using LinearAlgebra

@variables m1 m2 I1 I2
@variables a b h a2 L2
@variables Cf Cr C2
@variables V

M = [
    m1 + m2              -m2*(b+h)          -m2*a2;
    -m2*(b+h)            I1+m2*(b+h)^2       m2*a2*(b+h);
    -m2*a2               m2*a2*(b+h)         I2+m2*a2^2
]

Ct = [
    -Cf/V      -Cf*a/V          0          0;
    -Cr/V       Cr*b/V          0          0;
    -C2/V       C2*(b+h)/V    C2*L2/V     -C2
]

Cd = [
    Cf;
    0;
    0
]

T = [
    1    1      1;
    a   -b   -(b+h);
    0    0    -L2
]

Gv = [
    0   -(m1+m2)*V      0    0;
    0    m2*(b+h)*V     0    0;
    0    m2*a2*V        0    0
]

A3 = inv(M) * (T*Ct + Gv)
B3 = inv(M) * (T*Cd)

A4 = [
    A3;
    0 1 -1 0
]

B4 = [
    B3;
    0
]

A = [
    A4           zeros(Num,4,2);
    0 1 0 0 0 0;
    1 0 0 0 V 0
]

B = [
    B4;
    0;
    0
]

A = Symbolics.simplify.(A)
B = Symbolics.simplify.(B)

println("A = ")
display(A)

println("B = ")
display(B)