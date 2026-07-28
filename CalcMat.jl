using Symbolics
using LinearAlgebra

# Parameters
@variables m1 m2 I1 I2
@variables a b h a2 L2
@variables Cf Cr C2
@variables V

# Mass matrix
M = [
    m1 + m2              -m2*(b+h)          -m2*a2;
    -m2*(b+h)            I1+m2*(b+h)^2       m2*a2*(b+h);
    -m2*a2               m2*a2*(b+h)         I2+m2*a2^2
]

# Tire force matrix
Ct = [
    -Cf/V      -Cf*a/V          0          0;
    -Cr/V       Cr*b/V          0          0;
    -C2/V       C2*(b+h)/V    C2*L2/V     -C2
]

# Steering input matrix
Cd = [
    Cf;
    0;
    0
]

# Force/moment transformation
T = [
    1    1      1;
    a   -b   -(b+h);
    0    0    -L2
]

# Gyroscopic/Coriolis terms
Gv = [
    0   -(m1+m2)*V      0    0;
    0    m2*(b+h)*V     0    0;
    0    m2*a2*V        0    0
]

# Dynamic matrices
A3 = inv(M) * (T*Ct + Gv)
B3 = inv(M) * (T*Cd)

# Augment with articulation angle θ
A4 = [
    A3;
    0 1 -1 0
]

B4 = [
    B3;
    0
]

# Full six-state system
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

# Expand/simplify entries
A = Symbolics.simplify.(A)
B = Symbolics.simplify.(B)

println("A = ")
display(A)

println("B = ")
display(B)