function P = dl_ktc_precompute(solver)
% DL_KTC_PRECOMPUTE  Everything the KTC2023 forward solve needs, as plain
% arrays (no solver object), so that parallel workers stay light.
% The conductivity part of the FEM matrix is linear in the three vertex
% conductivities of each triangle, so it is precomputed once per vertex:
%   A0(sigma) = sum over triangles and vertices q of sigma(vertex q) * Kq.
m2 = solver.Mesh2;
HN = max(size(m2.H));
rows = zeros(36, HN); cols = rows; K1 = rows; K2 = rows; K3 = rows; V = zeros(36 * HN, 3);
e = eye(3);
for ii = 1:HN
    ind = m2.H(ii, :); gg = m2.g(ind, :);
    c = repmat(ind, 6, 1); r = repmat(ind.', 1, 6);
    rows(:, ii) = r(:); cols(:, ii) = c(:);
    k1 = solver.grinprodgausquadnode(gg, e(:, 1)); K1(:, ii) = k1(:);
    k2 = solver.grinprodgausquadnode(gg, e(:, 2)); K2(:, ii) = k2(:);
    k3 = solver.grinprodgausquadnode(gg, e(:, 3)); K3(:, ii) = k3(:);
    V((ii - 1) * 36 + (1:36), :) = repmat(ind([1, 3, 5]), 36, 1);
end
P.rows = rows(:); P.cols = cols(:); P.K = [K1(:), K2(:), K3(:)]; P.V = V;
P.ng2 = solver.ng2; P.n = solver.ng2 + solver.Nel - 1;
P.b = [zeros(solver.ng2, size(solver.Inj, 2)); solver.C' * solver.Inj];
P.Mmeas = solver.Mpat' * solver.C;
P.vincl = solver.vincl == 1;
P.sigmamin = solver.sigmamin; P.sigmamax = solver.sigmamax;
end
