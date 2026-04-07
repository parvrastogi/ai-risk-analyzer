clc;
clear;
close all;

% Load dataset
data = readmatrix('mitbih_test.csv');

X = data(:,1:end-1); % features
Y = data(:,end);     % labels

% Convert labels to categorical
Y = categorical(Y);

% Split data
cv = cvpartition(Y,'HoldOut',0.2);
Xtrain = X(training(cv),:);
Ytrain = Y(training(cv),:);

Xtest = X(test(cv),:);
Ytest = Y(test(cv),:);

% Train Random Forest
RF_model = TreeBagger(100, Xtrain, Ytrain, ...
    'OOBPrediction','On','Method','classification');

% Prediction
RF_pred = predict(RF_model, Xtest);
RF_pred = categorical(RF_pred);

% Accuracy
RF_acc = sum(RF_pred == Ytest)/numel(Ytest);
disp(['Random Forest Accuracy: ', num2str(RF_acc)]);

% Train SVM (multi-class)
SVM_model = fitcecoc(Xtrain, Ytrain);

% Prediction
SVM_pred = predict(SVM_model, Xtest);

% Accuracy
SVM_acc = sum(SVM_pred == Ytest)/numel(Ytest);
disp(['SVM Accuracy: ', num2str(SVM_acc)]);

% Train SVM (multi-class)
SVM_model = fitcecoc(Xtrain, Ytrain);

% Prediction
SVM_pred = predict(SVM_model, Xtest);

% Accuracy
SVM_acc = sum(SVM_pred == Ytest)/numel(Ytest);
disp(['SVM Accuracy: ', num2str(SVM_acc)]);

% Reshape for CNN
Xtrain_cnn = reshape(Xtrain', [187,1,1,size(Xtrain,1)]);
Xtest_cnn  = reshape(Xtest', [187,1,1,size(Xtest,1)]);

Ytrain_cnn = Ytrain;
Ytest_cnn = Ytest;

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

accuracy = [RF_acc, SVM_acc, CNN_acc];

figure;
bar(accuracy);
set(gca, 'XTickLabel', {'Random Forest','SVM','CNN'});
ylabel('Accuracy');
title('Model Comparison for Arrhythmia Detection');
grid on;

figure;
confusionchart(Ytest, RF_pred);
title('Random Forest Confusion Matrix');

figure;
confusionchart(Ytest, SVM_pred);
title('SVM Confusion Matrix');

figure;
confusionchart(Ytest_cnn, CNN_pred);
title('CNN Confusion Matrix');

% Convert to binary if needed
[label,score] = predict(SVM_model, Xtest);

[Xroc,Yroc,~,AUC] = perfcurve(Ytest, score(:,2), '1');

figure;
plot(Xroc,Yroc);
xlabel('False Positive Rate');
ylabel('True Positive Rate');
title(['ROC Curve (SVM), AUC = ', num2str(AUC)]);