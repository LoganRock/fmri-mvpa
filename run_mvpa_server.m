function output = run_mvpa_server(varargin)
%RUN_MVPA_SERVER Run a stage of the shared fMRI pipeline on a Linux server.
%   run_mvpa_server('preflight')
%   run_mvpa_server('study', manifest, outputDir, '--phase', 'inference')
%   run_mvpa_server('atlas', atlasConfig, atlasOutput)
%   run_mvpa_server('lss', lssConfig, lssOutput)
%   run_mvpa_server('anatomy', manifest, outputDir, '--variant', 'strict')
%   run_mvpa_server('observed', manifest, outputDir, '--jobs', '4')
%   run_mvpa_server('report', resultsDir, reportDir, '--group-atlas', atlasConfig)
%   run_mvpa_server('freeview', atlasOutput)

    if ~isunix || ismac
        error('fmri:ServerPlatform', 'Run this entry point in MATLAB on Linux.');
    end
    if isempty(varargin)
        error('fmri:MissingStage', 'Specify preflight, atlas, freeview, glm-mask, lss, anatomy, observed, inference, report or study.');
    end
    labPath = '/home/jpoppenk/Documents/MATLAB/';
    if isfolder(labPath)
        addpath(labPath);
    end
    launcher = fullfile(fileparts(mfilename('fullpath')), 'server_pipeline.sh');
    quotedArgs = cellfun(@shell_quote, [{launcher}, varargin], 'UniformOutput', false);
    command = ['bash ' strjoin(quotedArgs, ' ') ' 2>&1'];
    [status, output] = system(command, '-echo');
    if status ~= 0
        error('fmri:PipelineFailed', 'Pipeline exited with status %d.', status);
    end
end

function quoted = shell_quote(value)
    if isstring(value) && isscalar(value)
        value = char(value);
    end
    if ~ischar(value) || size(value, 1) ~= 1 || any(value == char(0))
        error('fmri:InvalidArgument', 'Each stage and option must be a text scalar.');
    end
    apostrophe = char(39);
    quoted = [apostrophe strrep(value, apostrophe, char([39 34 39 34 39])) apostrophe];
end
