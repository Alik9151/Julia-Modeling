using Symbolics, LinearAlgebra, Latexify, ImageInTerminal

@variables s C_f C_r C_t m U a b c h I_z l_h I_t

matA = [s+(C_f+C_r+C_t)/(m*U) -(a*C_f+C_r*b)/(m*U) -(c*C_t)/(m*U) 0;(a*C_f-b*C_r-h*C_t)+(U*I_z) s+(a^2*C_f+b^2*C_r)/(U*I_z) (h*C_t*c)/(U*I_z) 0;(l_h*C_t)+(U*I_t) 0 s-(l_h*C_t*c)/(U*I_t) 0;0 1 -1 s;];

latexify(matA) |> render

matA_inv = (inv(matA));

# latexify(matA_inv) |> render

determinant = det(matA) * s

matB = [C_f/m;(a*C_f)/I_z; 0;0;];

matComb = matA_inv * matB;

matC = [0 0 0 1;];

transfer_fcn = matComb * matC;