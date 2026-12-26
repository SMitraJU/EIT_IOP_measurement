% run_dl_data.m  -  Deep-learning extension, step 1: simulate training data
% for a learned reconstruction of the KTC2023 tank.
%
% Before running, write the phantom and geometry lists with
%   python python_dl/make_dl_phantoms.py            (or --quick for a short test)
% Then run (can take several hours; safe to stop and restart, finished chunks are kept):
%   run('conformal_eit/run_dl_data.m')
% Afterwards:
%   python python_dl/build_noise_bank.py
%   python python_dl/assemble_dl_dataset.py
clear; close all;
here = fileparts(mfilename('fullpath'));
proj = fileparts(here);
cd(proj);
run(fullfile(proj, 'init_env.m'));
addpath(fullfile(here, 'conformal'), fullfile(here, 'recon'), fullfile(here, 'sim'), ...
    fullfile(here, 'real'), fullfile(here, 'experiments'), fullfile(here, 'dl'));
c = dl_cfg(here);
for f = {c.phantom_csv, c.geom_csv}
    if ~exist(f{1}, 'file')
        error('Missing %s: run python python_dl/make_dl_phantoms.py first.', f{1});
    end
end
dl_gen_ktc(c, proj);
