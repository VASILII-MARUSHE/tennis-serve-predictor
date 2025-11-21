# Solution

## Preprocessing 

First, I combined the three datasets into a single unified dataset by joining them on their respective IDs.

Next, I removed observations with values outside the valid range (less than 0 or greater than 2), since these represented clear data entry errors.

To handle missing values in quantitative variables, I applied a K-Nearest Neighbors (KNN) imputer with $k = 5$. The imputer learns patterns from non-missing observations and predicts missing values based on the most similar samples.

Before applying the KNN imputer, I normalized all numeric features to the $[0,1]$ range using MinMax scaling. This step ensured that variables on different scales would not distort the distance calculations used in KNN.

Finally, after imputation, I adjusted the imputed values to preserve the original variable distributions. Specifically, for each feature, I replaced missing values using quantiles from the empirical distribution of the non-missing data. This approach helps maintain the shape of the original distribution and avoids artificially reducing variability in the dataset.

I decided to not include any imputation for country variable because I don't think that this variable will be informative for us. 

## Data Preparation

After merging the datasets and imputing missing values, each row represented a single player–match combination. Since the prediction target is the sum of serve_success for both players in a match, it was not reasonable to model players independently. To resolve this, I transformed the dataset into a wide format where, for each match, the information of the second player was attached to the first player’s row. The variables corresponding to the second player were renamed with the suffix _p2 to distinguish them from the first player’s features.

Once the transformation was complete, I removed duplicate records and dropped identifier variables such as match_id, player_id, and tour_id, as well as country-related columns that were not relevant for prediction. For feature construction, I summed the statistics of both players in order to obtain match-level values. The only exception was the ranking variables, which I kept separately for each player because relative ranking provides important predictive information. The target variable was then defined as the sum of serve_success for the two players in each match.

# Modeling

## Random Forest Classifier

After analyzing how the variables explain the target $y$, I found that the data contains a considerable amount of noise, which makes regression more challenging. To address this, I decided to first train a classifier that predicts whether serve_success is less than $1$ or greater. For this purpose, I used a Random Forest model, which achieved an AUC score of $0.72$ on the training set and around $0.71$ on the test set. These results suggest that the model is not overfitting and should generalize reasonably well to new data. The predicted probabilities from this classifier are later incorporated into the final regression model, which I will describe in the next steps.

## Random Forest Regressors

After training the classifier, I decided to use cross-validation in order to obtain more robust probability estimates. I applied the classifier using five folds and averaged the results to reduce variance. Based on these probabilities, I trained two separate Random Forest regressors: one on the subset of data where the classifier predicted values below $1$, and another on the subset where it predicted values above $1$. For future predictions, I use the outputs of both regressors, combining them into a single forecast by weighting their predictions according to the probabilities produced by the classifier. I also checked result of prediction **MAE** on test set was $0.03$ (I predicted not in the procent, but for prediction result will be in procents) 


## Pros

This approach allows the model to adapt flexibly to the uncertainty of each case. When the classifier is more confident that an observation belongs to one regime, the corresponding regressor has more influence on the final prediction. In situations where the classifier is less certain, the final prediction becomes a smoother blend of both models. This reduces the risk of misclassifications and improves stability in noisy data.

Random Forest models are also naturally robust to outliers, non-linear relationships, and complex feature interactions. The blended structure further helps to mitigate bias in extreme ranges of the target variable. The reported metrics, with solid ROC AUC values and a low test MAE, suggest that the model is generalizing well and not simply overfitting the training data.

## Cons

At the same time, this approach introduces additional complexity into the modeling pipeline. Instead of relying on a single model, it requires training and maintaining a classifier together with two separate regressors, which increases both computation time and implementation overhead. Random Forests are also relatively slow compared to gradient boosting methods, especially when the number of trees is large. Finally, while Random Forests perform well in practice, they are often treated as “black-box” models, which makes interpretability and explaining individual predictions more difficult.

## Suitability for Production Use in Trading
At this stage, the model demonstrates promising predictive accuracy, but it is not yet ready for direct deployment in a trading environment. Several important aspects still need to be addressed before the model can be considered production-ready.

One limitation is the absence of backtesting, meaning the profitability of the model's generated signals has not yet been evaluated within realistic trading strategies. Another concern is the stability of the features, given that many variables are imputed and the robustness of the model to missing or erroneous data in real time remains untested. Changes in market dynamics, such as shifts in tournament structures or player characteristics, could also reduce the model’s ability to generalise over time. Finally, Random Forest inference can be relatively slow, which could be problematic if the model needs to deliver predictions on a large scale in a low-latency trading setup.


## Recommended Next Steps Before Production

Before moving the model into a production environment, several steps should be taken to ensure reliability, stability, and practical usability. A key priority is to perform thorough backtesting using historical betting odds and match outcomes. This will allow evaluation of profitability, drawdowns, and risk-adjusted returns such as the Sharpe ratio, which are essential for assessing whether the model has real trading value.

It will also be important to test the stability of the features. Since many of them are imputed, the model should be evaluated under scenarios where data is missing, noisy, or delayed to confirm that predictions remain reliable. Regular retraining and monitoring will be necessary to address data drift and adapt to evolving tournament formats and player dynamics.

From a modeling perspective, it would be valuable to experiment with alternative algorithms such as gradient boosting (XGBoost or LightGBM), which may provide faster inference and potentially stronger performance compared to Random Forests. At the same time, interpretability methods like SHAP could help identify which features drive predictions and build more confidence in the model’s outputs.