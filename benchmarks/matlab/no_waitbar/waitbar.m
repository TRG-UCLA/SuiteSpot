function h = waitbar(varargin)
% No-op stand-in for MATLAB's waitbar, put ahead of it on the path to time CS_Selection without its
% progress bar (benchmarks/matlab/run_cs_selection.m, option noWaitbar).  CS_Selection is unchanged.
h = gobjects(0);
end
