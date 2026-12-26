function dl_gen_kit(root, proj, tanks, use_parallel)
% DL_GEN_KIT  Noise-free training data for the KIT4/KIT5 tanks (deep-learning
% extension). For each tank the phantoms in data/dl/kit/kit_<tank>_phantoms.csv
% (written by python_dl/make_kit_dl_phantoms.py) are simulated on the fine
% model of exp8_kit_real.m (T.fm_sim), with the contact impedance of every
% electrode scaled per tank geometry by the factors in kit_<tank>_geoms.csv.
% Voltages are mapped to the units of the reconstruction model exactly as the
% real data in exp8_kit_real.m:
%   y = (v_phantom - v_water) / scl_g,  scl_g = <vh_rec, v_water> / |vh_rec|^2
% Results go in chunks to data/dl/kit/<tank>/chunk_XXXX.mat; finished chunks
% are skipped when the script is run again.
if nargin < 3 || isempty(tanks), tanks = {'cyl', 'chest', 'head'}; end
if nargin < 4, use_parallel = true; end
k = kit_cfg(false);
odir = fullfile(root, 'data', 'dl', 'kit');
par = false;
if use_parallel && license('test', 'Distrib_Computing_Toolbox')
    delete(gcp('nocreate'));
    pool = parpool('Processes');
    dirs = strsplit(path, pathsep); dirs = strjoin(dirs(startsWith(dirs, proj)), pathsep);
    ok = fetchOutputs(parfevalOnAll(pool, @worker_setup, 1, fullfile(proj, 'init_env.m'), dirs));
    if ~all(ok), error('EIDORS could not be loaded on every parallel worker.'); end
    fprintf('> %d parallel workers ready\n', pool.NumWorkers);
    par = true;
end
for t = tanks
    name = t{1};
    T = kit_tank(name, k, root);
    Ph = readmatrix(fullfile(odir, ['kit_' name '_phantoms.csv']));   % id, gid, params...
    G = readmatrix(fullfile(odir, ['kit_' name '_geoms.csv']));       % gid, zfac_1..L
    L = numel(T.fm_sim.electrode);
    if size(G, 2) ~= 1 + L, error('%s geoms: %d columns, expected %d', name, size(G, 2), 1 + L); end
    cdir = fullfile(odir, name); if ~exist(cdir, 'dir'), mkdir(cdir); end
    vh_rec = fwd_solve(mk_image(T.fm_rec, 1)); vh_rec = vh_rec.meas;
    z0 = k.z_contact / T.scale;
    fprintf('\n=== %s: %d phantoms on %d geometries ===\n', name, numel(unique(Ph(:, 1))), size(G, 1));
    t_all = tic; n_done = 0;
    for gi = 1:size(G, 1)
        g = G(gi, 1);
        fout = fullfile(cdir, sprintf('chunk_%04d.mat', gi));
        if exist(fout, 'file'), continue; end
        fm = T.fm_sim;
        for e = 1:L, fm.electrode(e).z_contact = z0 * G(gi, 1 + e); end
        Tg = T; Tg.fm_sim = fm;
        v0 = fwd_solve(mk_image(fm, 1)); v0 = v0.meas;
        scl_g = (vh_rec' * v0) / (vh_rec' * vh_rec);
        rows = Ph(Ph(:, 2) == g, :);
        ids = unique(rows(:, 1))';
        tgs = cell(1, numel(ids));
        for i = 1:numel(ids), tgs{i} = rows(rows(:, 1) == ids(i), 3:end); end
        Y = zeros(numel(v0), numel(ids), 'single');
        if par
            parfor i = 1:numel(ids)
                Y(:, i) = single(solve_one(Tg, k, tgs{i}, v0, scl_g));
            end
        else
            for i = 1:numel(ids)
                Y(:, i) = single(solve_one(Tg, k, tgs{i}, v0, scl_g));
            end
        end
        gid = g * ones(1, numel(ids)); %#ok<NASGU>
        save(fout, 'Y', 'ids', 'gid', '-v7');
        n_done = n_done + numel(ids); el = toc(t_all);
        fprintf('  %s geometry %d/%d saved (%.2f s per phantom, %.1f min so far)\n', ...
            name, gi, size(G, 1), el / n_done, el / 60);
        eidors_cache('clear_all');
        if par, wait(parfevalOnAll(gcp, @() eidors_cache('clear_all'), 0)); end
    end
end
fprintf('> Done: data in %s\n', odir);
end

function y = solve_one(T, k, tg, v0, scl_g)
img = mk_image(T.fm_sim, 1);
img.elem_data = kit_phantom_sigma(T, k, tg);
v = fwd_solve(img);
y = (v.meas - v0) / scl_g;
end

function ok = worker_setup(init, dirs)
evalc('run(init)');
addpath(dirs);
ok = exist('fwd_solve', 'file') > 0;
end
