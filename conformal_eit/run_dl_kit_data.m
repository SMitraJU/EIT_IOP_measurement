% run_dl_kit_data.m  -  training data for the deep-learning extension on the
% KIT4/KIT5 tanks. First write the phantom lists with
%   python python_dl/make_kit_dl_phantoms.py            (or --quick for a short test)
% then run:  run('conformal_eit/run_dl_kit_data.m')
% Resumable: finished chunks in data/dl/kit/<tank>/ are skipped.
clear; close all;
here = fileparts(mfilename('fullpath'));
proj = fileparts(here);
cd(proj);
run(fullfile(proj, 'init_env.m'));
addpath(fullfile(here, 'conformal'), fullfile(here, 'recon'), fullfile(here, 'sim'), ...
    fullfile(here, 'real'), fullfile(here, 'experiments'), fullfile(here, 'dl'));
dl_gen_kit(here, proj, {'cyl', 'chest', 'head'}, true);
