function S0 = dl_ktc_electrode(solver, z)
% DL_KTC_ELECTRODE  Electrode (contact impedance) part of the FEM matrix of the
% KTC2023 solver, for contact impedances z. It does not depend on the
% conductivity, so it is built once per tank geometry. Same formulas as
% EITFEM.SolveForward, but assembled sparsely: the original builds a dense
% (nodes x nodes) matrix in every call, which needs about 2 GB per worker.
z = max(z(:), solver.zmin);
m2 = solver.Mesh2; Nel = solver.Nel;
gN = max(size(m2.Node));
g = reshape([m2.Node.Coordinate], 2, gN)';
s = zeros(Nel, 1);
Mi = []; Mj = []; Mv = []; Ki = []; Kj = []; Kv = [];
for ii = 1:max(size(m2.H))
    el = m2.Element(ii);
    if isempty(el.Electrode), continue; end
    ind = el.Topology; Ind = el.Electrode{2}; InE = el.Electrode{1};
    a = g(Ind(1), :); b = g(Ind(2), :); c = g(Ind(3), :);
    s(InE) = s(InE) + 1 / z(InE) * solver.electrlen([a; c]);
    bb1 = solver.boundquad1([a; b; c]);
    bb2 = solver.boundquad2([a; b; c]);
    for il = 1:6
        e1 = find(ind(il) == Ind);
        if e1
            Mi(end + 1) = ind(il); Mj(end + 1) = InE; Mv(end + 1) = -1 / z(InE) * bb1(e1); %#ok<AGROW>
        end
        for im = 1:6
            e2 = find(ind(im) == Ind);
            if e1 & e2 %#ok<AND2>
                Ki(end + 1) = ind(il); Kj(end + 1) = ind(im); Kv(end + 1) = 1 / z(InE) * bb2(e1, e2); %#ok<AGROW>
            end
        end
    end
end
K = sparse(Ki, Kj, Kv, gN, gN);
M = sparse(Mi, Mj, Mv, gN, Nel) * solver.C;
Sd = solver.C' * sparse(diag(s)) * solver.C;
S0 = [K, M; M', Sd];
end
