function run_cs_selection(csDir, outDir, tStars, nGMs, seeds, noWaitbar)
% Conditional-spectrum benchmark with the original CS_Selection code of Baker and Lee
% (github.com/bakerjw/CS_Selection, commit 69ee206), run unmodified.
%
% The user inputs are set as in the "User inputs" block of MAIN_select_motions.m (the code's
% documented interface) for the scenario of the paper; the CS_Selection functions are then called
% in the order of MAIN_select_motions.m.  Plots, output files and time-series downloads, which
% MAIN does after the selection, are not run.  None of the CS_Selection files is changed.
%
% For every (T*, n) one file  <outDir>/cs_matlab_T<T*>_n<n>.mat  holds the candidate spectra and
% target computed by CS_Selection (so that SuiteSpot can be run on exactly the same problem) and,
% for every seed, the selected records, their scale factors and the wall-clock times.
%
% With noWaitbar = true, a no-op waitbar (benchmarks/matlab/no_waitbar) is put ahead of MATLAB's on the
% path, so that the progress bar of optimize_ground_motions, which is inside the timed block, costs
% nothing; the selections are unchanged.
%
% Usage (from a shell):
%   matlab -nodisplay -batch "addpath('benchmarks/matlab'); run_cs_selection('benchmarks/external/CS_Selection', 'benchmarks/results/matlab', [0.2 1 3], [10 20 30 40], 1:10)"

if nargin < 3, tStars = [0.2 1 3]; end
if nargin < 4, nGMs = [10 20 30 40]; end
if nargin < 5, seeds = 1:10; end
if nargin < 6, noWaitbar = false; end
if ~exist(outDir, 'dir'), mkdir(outDir); end
csDir = absolute_path(csDir);
outDir = absolute_path(outDir);
here = pwd;
cleanup = onCleanup(@() cd(here));
addpath(csDir);
if noWaitbar
    addpath(fullfile(fileparts(mfilename('fullpath')), 'no_waitbar'));
end
cd(csDir);   % screen_database loads 'Databases/<file>' relative to the working directory

env.matlab = version;
env.threads = maxNumCompThreads;
env.cs_selection_commit = strtrim(fileread(fullfile(csDir, 'COMMIT')));
env.no_waitbar = noWaitbar;

for tStar = tStars
    for nGM = nGMs
        %% User inputs, as in MAIN_select_motions.m
        selectionParams = struct();
        selectionParams.databaseFile = 'NGA_W2_meta_data';
        selectionParams.cond         = 1;
        selectionParams.arb          = 2;
        selectionParams.RotD         = 50;
        selectionParams.nGM          = nGM;
        selectionParams.Tcond        = tStar;
        selectionParams.Tmin         = 0.1;
        selectionParams.Tmax         = 10;
        selectionParams.TgtPer       = logspace(log10(selectionParams.Tmin), log10(selectionParams.Tmax), 30);
        selectionParams.SaTcond      = [];
        selectionParams.matchV       = 0;
        selectionParams.TminV        = 0.01;
        selectionParams.TmaxV        = 10;
        selectionParams.weightV      = 0.5;
        selectionParams.sepScaleV    = 1;
        selectionParams.TgtPerV      = logspace(log10(selectionParams.TminV), log10(selectionParams.TmaxV), 20);
        selectionParams.isScaled     = 1;
        selectionParams.maxScale     = 5;
        selectionParams.tol          = 10;
        selectionParams.optType      = 0;
        selectionParams.penalty      = 0;
        selectionParams.weights      = [1.0 2.0 0.3];
        selectionParams.nLoop        = 2;
        selectionParams.useVar       = 1;

        rup = struct();
        rup.M_bar      = 7;
        rup.Rjb        = 10;
        rup.eps_bar    = 2;
        rup.Vs30       = 400;
        rup.z1         = 999;
        rup.region     = 1;
        rup.Fault_Type = 1;
        % (parameters of the vertical-component model; unused when matchV = 0)
        rup.Rrup = 10; rup.Rx = 10; rup.W = 15; rup.Ztor = 0; rup.Zbot = 15; rup.dip = 90;
        rup.lambda = 0; rup.Fhw = 0; rup.Z2p5 = 1; rup.Zhyp = 10; rup.FRV = 0; rup.FNM = 0; rup.Sj = 0;

        allowedRecs = struct();
        allowedRecs.Vs30 = [-Inf Inf];
        allowedRecs.Mag  = [6 8.2];
        allowedRecs.D    = [0 50];
        allowedRecs.idxInvalid = [];
        nTrials = 20;

        %% Database and target, as in MAIN_select_motions.m (once per T* and n)
        t0 = tic;
        [SaKnown, selectionParams, indPer, knownPer, metadata] = screen_database(selectionParams, allowedRecs);
        IMs0 = struct();
        IMs0.sampleBig = log(SaKnown(:, indPer));
        tScreen = toc(t0);
        t0 = tic;
        targetSa = get_target_spectrum(knownPer, selectionParams, indPer, rup);
        selectionParams.lnSa1 = targetSa.meanReq(selectionParams.indTcond);
        tTarget = toc(t0);

        %% Selection, as in MAIN_select_motions.m, once per seed
        nS = numel(seeds);
        recID = zeros(nGM, nS);
        scaleFac = zeros(nGM, nS);
        seconds = zeros(1, nS);
        optimized = false(1, nS);
        for s = 1:nS
            t0 = tic;
            simulatedSpectra = simulate_spectra(targetSa, selectionParams, seeds(s), nTrials);
            IMs = find_ground_motions(selectionParams, simulatedSpectra, IMs0);
            if ~within_tolerance(IMs.sampleSmall, targetSa, selectionParams)
                IMs = optimize_ground_motions(selectionParams, targetSa, IMs);
                optimized(s) = true;
            end
            seconds(s) = toc(t0);
            recID(:, s) = IMs.recID;
            scaleFac(:, s) = IMs.scaleFac;
            fprintf('T* = %g s, n = %d, seed %d: %.2f s\n', tStar, nGM, seeds(s), seconds(s));
        end

        out = struct();
        out.t_star = tStar; out.n = nGM; out.seeds = seeds;
        out.periods = selectionParams.TgtPer; out.ind_tcond = selectionParams.indTcond;
        out.sample_big = IMs0.sampleBig; out.allowed_index = metadata.allowedIndex;
        out.mean_req = targetSa.meanReq; out.cov_req = targetSa.covReq; out.stdevs = targetSa.stdevs;
        out.rec_id = recID; out.scale_fac = scaleFac; out.seconds = seconds; out.optimized = optimized;
        out.screen_seconds = tScreen; out.target_seconds = tTarget; out.env = env;
        save(fullfile(outDir, sprintf('cs_matlab_T%g_n%d.mat', tStar, nGM)), '-struct', 'out', '-v7');
    end
end
end

function p = absolute_path(p)
% Absolute path of an existing folder, without Java (a MATLAB installation may have no Java runtime).
d = dir(p);
p = d(1).folder;
end
