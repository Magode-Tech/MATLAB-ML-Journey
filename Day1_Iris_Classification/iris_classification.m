%% Iris Flower Classification - Day 1 Project
% Author: [Your Name Here]
% Date: [Today's Date]
% Description: Classify iris flowers into 3 species (setosa, versicolor, 
%              virginica) using sepal and petal measurements. 
%              Compares Decision Tree, KNN, and SVM classifiers.
% Dataset: Fisher's Iris (built into MATLAB)
% Toolbox: Statistics and Machine Learning Toolbox

clear; clc; close all;
%% Step 1: Load the Iris Dataset
load fisheriris

% Check what variables were loaded
whos
%% Step 2: Inspect the Data

% View the first 10 rows of measurements
disp('First 10 rows of measurements:');
disp(meas(1:10, :));

% View the first 10 species labels
disp('First 10 species labels:');
disp(species(1:10));

% View the last 10 species labels (to see different species)
disp('Last 10 species labels:');
disp(species(141:150));

% Count how many flowers of each species
disp('Class distribution:');
tabulate(species);
%% Step 3: Convert Matrix to Table

% Create a table from the measurements matrix
% Give each column a meaningful name
data = array2table(meas, ...
    'VariableNames', {'SepalLength', 'SepalWidth', 'PetalLength', 'PetalWidth'});

% Add the species column to the table
data.Species = species;

% Display the first 8 rows of the table
disp('First 8 rows of the table:');
head(data, 8)

% Display the size of the table
fprintf('Table size: %d rows × %d columns\n', height(data), width(data));
%% Step 4: Visualize the Data

% --- Plot 1: Scatter plot of Petal Length vs Petal Width ---
figure;  % Open a new figure window
gscatter(data.PetalLength, data.PetalWidth, data.Species, 'rgb', 'osd', 8);
xlabel('Petal Length (cm)');
ylabel('Petal Width (cm)');
title('Iris Species - Petal Measurements');
legend('Location', 'best');
grid on;

% --- Plot 2: Scatter plot of Sepal Length vs Sepal Width ---
figure;  % Open another new figure window
gscatter(data.SepalLength, data.SepalWidth, data.Species, 'rgb', 'osd', 8);
xlabel('Sepal Length (cm)');
ylabel('Sepal Width (cm)');
title('Iris Species - Sepal Measurements');
legend('Location', 'best');
grid on;

% --- Plot 3: All features pairwise (advanced visualization) ---
figure;
gplotmatrix(meas, [], species, 'rgb', 'osd', [], 'on', '', ...
    {'Sepal Length', 'Sepal Width', 'Petal Length', 'Petal Width'});
sgtitle('Pairwise Feature Plot - All Iris Features');
%% Step 5: Split Data into Training and Testing Sets

% Set random seed for reproducibility
% (so you and clients get the same results every time)
rng(42);

% Create a partition: 70% training, 30% testing
% 'HoldOut' = simple one-time split
% 0.3 = hold out 30% for testing
cv = cvpartition(data.Species, 'HoldOut', 0.3);

% Extract training and testing data using the partition
trainData = data(training(cv), :);  % 70% for training
testData  = data(test(cv), :);      % 30% for testing

% Display the size of each set
fprintf('Total samples:    %d\n', height(data));
fprintf('Training samples: %d (%.1f%%)\n', height(trainData), ...
        height(trainData)/height(data)*100);
fprintf('Testing samples:  %d (%.1f%%)\n', height(testData), ...
        height(testData)/height(data)*100);

% Verify class distribution is preserved (stratified split)
disp(' ');
disp('Training set class distribution:');
tabulate(trainData.Species);

disp('Testing set class distribution:');
tabulate(testData.Species);
%% Step 6: Train Three Different Classifiers

% --- Model 1: Decision Tree ---
disp('Training Decision Tree...');
treeModel = fitctree(trainData, 'Species');

% --- Model 2: K-Nearest Neighbors (KNN) ---
disp('Training K-Nearest Neighbors...');
knnModel = fitcknn(trainData, 'Species', 'NumNeighbors', 5);

% --- Model 3: Support Vector Machine (SVM, multi-class) ---
disp('Training Support Vector Machine...');
svmModel = fitcecoc(trainData, 'Species');

disp(' ');
disp('✅ All 3 models trained successfully!');
%% Step 7: Evaluate the Models on Test Data

% --- Make predictions on the test set ---
disp('Making predictions on test data...');

treePred = predict(treeModel, testData);
knnPred  = predict(knnModel, testData);
svmPred  = predict(svmModel, testData);

% --- Get the true labels from the test set ---
trueLabels = testData.Species;

% --- Calculate accuracy for each model ---
treeAcc = mean(strcmp(treePred, trueLabels)) * 100;
knnAcc  = mean(strcmp(knnPred,  trueLabels)) * 100;
svmAcc  = mean(strcmp(svmPred,  trueLabels)) * 100;

% --- Display results in a clean format ---
disp(' ');
disp('========================================');
disp('       MODEL ACCURACY COMPARISON        ');
disp('========================================');
fprintf('Decision Tree Accuracy:   %.2f%%\n', treeAcc);
fprintf('KNN (k=5) Accuracy:       %.2f%%\n', knnAcc);
fprintf('SVM (ECOC) Accuracy:      %.2f%%\n', svmAcc);
disp('========================================');

% --- Identify the best model ---
[bestAcc, bestIdx] = max([treeAcc, knnAcc, svmAcc]);
modelNames = {'Decision Tree', 'KNN', 'SVM'};
fprintf('\n🏆 Best Model: %s with %.2f%% accuracy\n', ...
        modelNames{bestIdx}, bestAcc);
%% Step 8: Create Confusion Matrices for All 3 Models

% --- Confusion Matrix for Decision Tree ---
figure;
confusionchart(trueLabels, treePred, ...
    'Title', 'Decision Tree Confusion Matrix', ...
    'RowSummary', 'row-normalized', ...
    'ColumnSummary', 'column-normalized');

% --- Confusion Matrix for KNN ---
figure;
confusionchart(trueLabels, knnPred, ...
    'Title', 'KNN Confusion Matrix', ...
    'RowSummary', 'row-normalized', ...
    'ColumnSummary', 'column-normalized');

% --- Confusion Matrix for SVM ---
figure;
confusionchart(trueLabels, svmPred, ...
    'Title', 'SVM Confusion Matrix', ...
    'RowSummary', 'row-normalized', ...
    'ColumnSummary', 'column-normalized');

disp('✅ Confusion matrices created!');
%% Step 9: Save Plots for Portfolio

% Make sure all figures are open
% (they should be from previous steps)

% Save each figure
% Note: Figure numbers depend on order they were created

% Save scatter plots
saveas(figure(1), 'plot_petal_scatter.png');
saveas(figure(2), 'plot_sepal_scatter.png');
saveas(figure(3), 'plot_pairwise.png');

% Save confusion matrices
saveas(figure(4), 'confusion_tree.png');
saveas(figure(5), 'confusion_knn.png');
saveas(figure(6), 'confusion_svm.png');

disp('✅ All plots saved as PNG files!');