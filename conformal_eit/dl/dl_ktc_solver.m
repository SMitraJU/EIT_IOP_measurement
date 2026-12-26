function S = dl_ktc_solver(c, K)
% DL_KTC_SOLVER  The KTC2023 organisers' own forward solver (2D complete
% electrode model on their dense mesh, real electrode widths), set up with the
% injection and measurement patterns of the data.
%   S.solver  EITFEM object      S.g    node coordinates (metres)
%   S.R       tank radius        S.z0   nominal contact impedance
%   S.v0      voltages for homogeneous water (conductivity 1, contact S.z0)
d = c.ktc_codes;
if ~exist(fullfile(d, 'EITFEM.m'), 'file')
    error('KTC2023 codes not found in %s', d);
end
addpath(d, fullfile(d, 'MiscCodes'));
M = load(fullfile(d, 'Mesh_dense.mat'), 'Mesh', 'Mesh2');
vincl = true(numel(K.Uelref), 1);
S.solver = EITFEM(M.Mesh, M.Mesh2, K.Inj, K.Mpat, vincl, []);
S.g = M.Mesh.g;
S.R = (max(S.g(:, 1)) - min(S.g(:, 1))) / 2;
S.zmin = 1e-6;                                   % the solver's smallest allowed value
S.z0 = 3e-6 * ones(size(K.Inj, 1), 1);           % nominal; geometries scale it by 1/3..3
S.P = dl_ktc_precompute(S.solver);
S.v0 = dl_ktc_forward(S.P, ones(size(S.g, 1), 1), dl_ktc_electrode(S.solver, S.z0));
% check the light-weight forward function against the organisers' original once
sg = 1 + 0.5 * (S.g(:, 1) > 0);
u1 = S.solver.SolveForward(sg, S.z0);
u2 = dl_ktc_forward(S.P, sg, dl_ktc_electrode(S.solver, S.z0));
if norm(u1 - u2) > 1e-8 * norm(u1)
    error('dl_ktc_forward differs from EITFEM.SolveForward (relative %.2g).', norm(u1 - u2) / norm(u1));
end
S.solver.A = []; S.solver.b = []; S.solver.theta = []; S.solver.Pot = []; S.solver.QC = [];
if numel(S.v0) ~= numel(K.Uelref)
    error('KTC solver gives %d voltages, the data have %d.', numel(S.v0), numel(K.Uelref));
end
end
