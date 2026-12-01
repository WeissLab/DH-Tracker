function export_tables(outputDir)
% Convert Python interchange payloads to native MATLAB tables, then verify.
files = dir(fullfile(outputDir, '*_payload.mat'));
manifest = fullfile(outputDir, 'run_info.json');
raw = '';
if isfile(manifest)
    raw = fileread(manifest);
    info = jsondecode(raw);
    if isfield(info, 'calibration') && isstruct(info.calibration) && ...
            isfield(info.calibration, 'localization_state') && strcmp(info.calibration.localization_state, 'pending')
        error('Finish the interrupted calibration before exporting native tables.');
    end
    if isfield(info, 'movies')
        names = completedMovieNames(info.movies, raw);
        wanted = strcat(names(:), "_payload.mat");
        missing = wanted(~ismember(wanted, string({files.name})));
        if ~isempty(missing)
            error('Missing localization payload for this run: %s', strjoin(missing, ', '));
        end
        files = files(ismember(string({files.name}), wanted));
    end
end
if isfolder(fullfile(outputDir, '.coordinate-migration.pending'))
    error('Finish the interrupted coordinate conversion before exporting native tables.');
end
for k = 1:numel(files)
    s = load(fullfile(files(k).folder, files(k).name));
    localizations = array2table(s.localizationMatrix, 'VariableNames', ...
        {'x1','x2','xMean','y1','y2','yMean','angleDegrees','zMicrons','frame_number','track_number'});
    if isfield(s, 'qualityNames')
        qualityNames = cellstr(s.qualityNames);
        fitQuality = array2table(s.fitQualityMatrix, 'VariableNames', qualityNames(:)');
    else
        fitQuality = array2table(s.fitQualityMatrix, 'VariableNames', ...
            {'residualRMS','minLobeSNR','jointEmitterCount','lobeSeparationPixels'});
        fitQuality.zStatus = s.zStatus;
    end
    calibrationNames = {'zMicrons','angleDegrees','beadCount','angleMADDegrees','separationPixels'};
    calibration = array2table(s.calibrationMatrix, 'VariableNames', ...
        calibrationNames(1:size(s.calibrationMatrix, 2)));
    interpolatedNames = {'zMicrons','unwrappedAngleDegrees','separationPixels'};
    interpolatedCalibration = array2table(s.interpolatedCalibration, ...
        'VariableNames', interpolatedNames(1:size(s.interpolatedCalibration, 2)));
    metadata = jsondecode(s.metadataJSON);
    if isfield(metadata, 'endpoint_risk_margin_um')
        zRange = metadata.calibration_supported_z_um;
        margin = metadata.endpoint_risk_margin_um;
        % The calibration limits and margin in the payload are in stage microns.
        % Use the same scale as the exported localization depths.
        if isfield(metadata, 'axial_scale')
            zRange = zRange * metadata.axial_scale;
            margin = margin * metadata.axial_scale;
        end
        fitQuality.zEndpointRisk = localizations.zMicrons < zRange(1)+margin | ...
            localizations.zMicrons > zRange(2)-margin;
    else
        fitQuality.zEndpointRisk = abs(localizations.zMicrons) > 25;
    end
    localizations.Properties.VariableUnits = {'pixel','pixel','pixel','pixel','pixel','pixel','degree','micron','',''};
    vars = {'localizations','fitQuality','calibration','interpolatedCalibration','metadata'};
    if isfield(s, 'correctedMatrix')
        corrected = array2table(s.correctedMatrix, 'VariableNames', {'xCorrected','yCorrected'});
        vars = [vars, {'corrected'}];
    end
    if isfield(s, 'stabilizedMatrix')
        stabilized = array2table(s.stabilizedMatrix, 'VariableNames', {'xStabilized','yStabilized','zStabilized'});
        drift = array2table(s.driftMatrix, 'VariableNames', {'frame_number','dx','dy','dz'});
        vars = [vars, {'stabilized','drift'}];
    end
    name = [files(k).name(1:end-length('_payload.mat')), '_localizations.mat'];
    dest = fullfile(outputDir, name);
    staged = [tempname(outputDir), '.mat'];
    cleanup = onCleanup(@() removeTemp(staged));
    save(staged, vars{:}, '-v7.3');
    check = load(staged);
    assert(istable(check.localizations) && width(check.localizations) == 10);
    assert(height(check.localizations) == size(s.localizationMatrix, 1));
    assert(isequaln(check.localizations{:,:}, s.localizationMatrix));
    if isfolder(fullfile(outputDir, '.coordinate-migration.pending')) || ...
            (isfile(manifest) && ~strcmp(fileread(manifest), raw)) || (~isempty(raw) && ~isfile(manifest))
        error('Run information changed during export. Reopen the completed run.');
    end
    [ok, message] = movefile(staged, dest, 'f');
    assert(ok, '%s', message);
    clear cleanup;
    fprintf('Verified %s: %d localization rows, native MATLAB table.\n', name, height(localizations));
end
end

function names = completedMovieNames(movies, raw)
if ~isstruct(movies)   % Old manifests sometimes stored an array of movie names.
    names = string(movies);
    return
end
entries = struct2cell(movies);
if all(cellfun(@(e) isstruct(e) && isfield(e, 'name'), entries))
    names = strings(0, 1);
    for k = 1:numel(entries)
        e = entries{k};
        if ~isfield(e, 'localization_state') || strcmp(e.localization_state, 'complete')
            names(end+1, 1) = string(e.name); %#ok<AGROW>
        end
    end
    if isempty(names) && ~isempty(entries)
        error('This run has no completed movie localizations to export.');
    elseif numel(names) < numel(entries)
        fprintf('Skipping %d unfinished movie(s).\n', numel(entries)-numel(names));
    end
    return
end
if any(cellfun(@(e) isstruct(e) && isfield(e,'localization_state') && strcmp(e.localization_state,'pending'), entries))
    error('Finish the interrupted localization run before exporting its tables.');
end
% jsondecode changes legacy keys such as "1 ms", "bead-1" and "bead.1" into
% MATLAB identifiers. Read the original keys of the top-level movies object.
tokens = regexp(raw, '"(?:[^"\\]|\\.)*"|[{}\[\]:]', 'match');
depth = 0;
inMovies = false;
names = strings(0, 1);
for k = 1:numel(tokens)
    token = tokens{k};
    if strcmp(token, '{') || strcmp(token, '[')
        depth = depth + 1;
    elseif strcmp(token, '}') || strcmp(token, ']')
        depth = depth - 1;
        if inMovies && depth == 1, return; end
    elseif k < numel(tokens) && token(1) == '"' && strcmp(tokens{k+1}, ':')
        if inMovies && depth == 2
            names(end+1, 1) = string(jsondecode(token)); %#ok<AGROW>
        elseif depth == 1 && strcmp(jsondecode(token), 'movies')
            inMovies = true;
        end
    end
end
end

function removeTemp(path)
if isfile(path), delete(path); end
end
