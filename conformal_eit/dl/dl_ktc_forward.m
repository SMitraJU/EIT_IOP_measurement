function u = dl_ktc_forward(P, sigma, S0)
% DL_KTC_FORWARD  Measured voltages of the KTC2023 solver for nodal
% conductivity sigma. P from dl_ktc_precompute, S0 (electrode part) from
% dl_ktc_electrode. Same result as EITFEM.SolveForward (checked in
% dl_ktc_solver.m), without loops and without the solver object.
sigma = min(max(sigma(:), P.sigmamin), P.sigmamax);
vals = sum(P.K .* sigma(P.V), 2);
A = sparse(P.rows, P.cols, vals, P.n, P.n) + S0;
th = A \ P.b;
U = P.Mmeas * th(P.ng2 + 1:end, :);
u = U(:);
u = u(P.vincl);
end
