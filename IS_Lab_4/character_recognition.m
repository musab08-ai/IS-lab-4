
close all; clear all; clc;

%% ---- Settings (edit these) ----
train_file = 'train_data.png';            % image with the training symbols
num_rows   = 8;                           % symbol rows in train_data.png (even number)
symbols    = 'ABCDEFGHIJK';               % symbols of one row, in the order written
% (check against Figure 5; for digits use '0123456789')
test_files = {'test_kada.png', 'test_fikcija.png'};   % one word per image
test_words = {'KADA', 'FIKCIJA'};         % what is really written there
rbf_sizes  = [13 10 8 6 4 3 2];           % RBF sizes to compare (first one = 13)
spread_list = [1 2 3 4 5 7];              % candidate spread values
chosen_n   = 6;                           % smaller RBF size for the final test

num_symbols = numel(symbols);

%% ---- Features of the training image ----
features = extract_features(train_file, num_rows);
P = cell2mat(features);                   % 35 x (num_symbols*num_rows)
T = repmat(eye(num_symbols), 1, num_rows);% desired outputs (one-hot)
[~, true_class] = max(T);

%% ---- Cross-validation: every pair of rows is used once for validation ----
num_folds = num_rows/2;
acc = zeros(numel(spread_list), numel(rbf_sizes));
for a = 1:numel(spread_list)
    for j = 1:numel(rbf_sizes)
        fold_acc = zeros(1, num_folds);
        for f = 1:num_folds
            val_idx   = (2*f-2)*num_symbols+1 : 2*f*num_symbols;
            train_idx = setdiff(1:size(P,2), val_idx);
            % evalc hides the text that newrb prints
            evalc('net = newrb(P(:,train_idx), T(:,train_idx), 0, spread_list(a), rbf_sizes(j), 100);');
            [~, pred] = max(sim(net, P(:,val_idx)));
            fold_acc(f) = 100*mean(pred == true_class(val_idx));
        end
        acc(a,j) = mean(fold_acc);
    end
end

fprintf('\nCross-validated accuracy (%%): rows = spread, columns = RBF neurons\n');
fprintf('spread  '); fprintf('%6d', rbf_sizes); fprintf('\n');
for a = 1:numel(spread_list)
    fprintf('%6.1f  ', spread_list(a)); fprintf('%6.1f', acc(a,:)); fprintf('\n');
end
[~, best_a] = max(mean(acc,2));           % best spread, averaged over all sizes
spread = spread_list(best_a);
fprintf('\nChosen spread: %.1f\n', spread);

figure; plot(rbf_sizes, acc', 'o-', 'LineWidth', 1.3); grid on;
xlabel('RBF neurons'); ylabel('Cross-validated accuracy, %');
title('RBF accuracy against number of neurons');
legend(arrayfun(@(s) sprintf('spread %.1f', s), spread_list, 'UniformOutput', false), ...
    'Location', 'southeast');

%% ---- Final networks trained on all rows, then recognise the words ----
rbf_full  = newrb(P, T, 0, spread, 13, 100);         % template size
rbf_small = newrb(P, T, 0, spread, chosen_n, 100);   % chosen smaller size

fprintf('\n--- Recognition of the test words ---\n');
for t = 1:numel(test_files)
    Pt = cell2mat(extract_features(test_files{t}, 1));
    fprintf('Written: %s\n', test_words{t});
    fprintf('  RBF 13 neurons : %s\n', recognize(rbf_full, Pt, symbols));
    fprintf('  RBF %2d neurons : %s\n', chosen_n, recognize(rbf_small, Pt, symbols));
end

%% ---- helper ----
function s = recognize(net, P, symbols)
[~, idx] = max(sim(net, P));
s = symbols(idx);
end