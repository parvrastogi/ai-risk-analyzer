clc;
clear;
close all;

%% =========================================
% 1. LOAD DATASET
%% =========================================
data = readmatrix('mitbih_test.csv');

X = data(:,1:end-1);
Y = data(:,end);

Y = categorical(Y);

% Train-Test Split
cv = cvpartition(Y,'HoldOut',0.2);
Xtrain = X(training(cv),:);
Ytrain = Y(training(cv));

Xtest = X(test(cv),:);
Ytest = Y(test(cv));

%% =========================================
% 2. RANDOM FOREST
%% =========================================
RF_model = TreeBagger(100, Xtrain, Ytrain, ...
    'OOBPrediction','On','Method','classification');

RF_pred = predict(RF_model, Xtest);
RF_pred = categorical(RF_pred);

RF_acc = sum(RF_pred == Ytest)/numel(Ytest);
disp(['Random Forest Accuracy: ', num2str(RF_acc)]);

%% =========================================
% 3. SVM
%% =========================================
SVM_model = fitcecoc(Xtrain, Ytrain);

SVM_pred = predict(SVM_model, Xtest);

SVM_acc = sum(SVM_pred == Ytest)/numel(Ytest);
disp(['SVM Accuracy: ', num2str(SVM_acc)]);

%% =========================================
% 4. CNN PREPARATION
%% =========================================
Xtrain_cnn = reshape(Xtrain', [187,1,1,size(Xtrain,1)]);
Xtest_cnn  = reshape(Xtest', [187,1,1,size(Xtest,1)]);

Ytrain_cnn = Ytrain;
Ytest_cnn = Ytest;

%% =========================================
% 5. CNN MODEL
%% =========================================
layers = [
    imageInputLayer([187 1 1])

    convolution2dLayer([5 1],16,'Padding','same')
    batchNormalizationLayer
    reluLayer

    maxPooling2dLayer([2 1],'Stride',2)

    convolution2dLayer([5 1],32,'Padding','same')
    batchNormalizationLayer
    reluLayer

    fullyConnectedLayer(64)
    reluLayer

    fullyConnectedLayer(numel(categories(Y)))
    softmaxLayer
    classificationLayer
];

options = trainingOptions('adam', ...
    'MaxEpochs',5, ...
    'MiniBatchSize',128, ...
    'Verbose',false, ...
    'Plots','training-progress');

CNN_model = trainNetwork(Xtrain_cnn, Ytrain_cnn, layers, options);

CNN_pred = classify(CNN_model, Xtest_cnn);

CNN_acc = sum(CNN_pred == Ytest_cnn)/numel(Ytest_cnn);
disp(['CNN Accuracy: ', num2str(CNN_acc)]);

%% =========================================
% 6. COMPARISON GRAPH
%% =========================================
accuracy = [RF_acc, SVM_acc, CNN_acc];

figure;
bar(accuracy);
set(gca, 'XTickLabel', {'Random Forest','SVM','CNN'});
ylabel('Accuracy');
title('Model Comparison');
grid on;

%% =========================================
% 7. CONFUSION MATRICES
%% =========================================
figure;
confusionchart(Ytest, RF_pred);
title('Random Forest');

figure;
confusionchart(Ytest, SVM_pred);
title('SVM');

figure;
confusionchart(Ytest_cnn, CNN_pred);
title('CNN');

%% =========================================
% 8. LOAD NEW ECG CSV (TESTING)
%% =========================================
new_data = readmatrix('arrhythmia_187_features.csv');

if size(new_data,2) ~= 187
    error('CSV must have exactly 187 columns');
end

X_new = new_data;

%% =========================================
% 9. PREDICTIONS (FIXED)
%% =========================================
RF_pred_new = categorical(predict(RF_model, X_new));
SVM_pred_new = predict(SVM_model, X_new);

X_new_cnn = reshape(X_new', [187,1,1,size(X_new,1)]);

% FIX: Only ONE output
CNN_probs = predict(CNN_model, X_new_cnn);

% Get class index properly
[~, idx] = max(CNN_probs, [], 2);

% Convert to categorical labels
CNN_pred_new = categorical(idx);

%% =========================================
% 10. DETAILED ARRHYTHMIA OUTPUT (FIXED)
%% =========================================
for i = 1:size(X_new,1)

    label = idx(i) - 1;   % 🔥 FIX: convert 1–5 → 0–4
    confidence = max(CNN_probs(i,:)) * 100;

    fprintf('\n==============================\n');
    fprintf('Sample %d Analysis:\n', i);

    switch label
        case 0
            fprintf('Prediction  : NORMAL\n');
            fprintf('Severity    : None\n');
            fprintf('Description : Healthy ECG signal\n');

        case 1
            fprintf('Prediction  : Supraventricular Ectopic Beat\n');
            fprintf('Severity    : Mild\n');
            fprintf('Description : Early beat from upper chambers\n');

        case 2
            fprintf('Prediction  : Ventricular Ectopic Beat\n');
            fprintf('Severity    : Moderate\n');
            fprintf('Description : Abnormal beat from ventricles\n');

        case 3
            fprintf('Prediction  : Fusion Beat\n');
            fprintf('Severity    : Moderate to Severe\n');
            fprintf('Description : Mixed normal and abnormal beat\n');

        case 4
            fprintf('Prediction  : Unclassified Beat\n');
            fprintf('Severity    : Needs Attention\n');
            fprintf('Description : Irregular ECG pattern\n');
    end

    fprintf('Confidence  : %.2f %%\n', confidence);

    if label == 0
        fprintf('Final Result: NORMAL\n');
    else
        fprintf('Final Result: ARRHYTHMIA DETECTED\n');
    end
end