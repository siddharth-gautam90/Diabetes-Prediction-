import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics  import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns   

#read the data file
data = pd.read_csv("Dataset\diabetes.csv")
# print(data.head())
data.describe()
data.info()
data.isnull

# Replace 0 values with there columns mean
data['BMI'] = data['BMI'].replace(0, data['BMI'].mean())
data['BloodPressure'] = data['BloodPressure'].replace(0, data['BloodPressure'].mean())
data['Glucose'] = data['Glucose'].replace(0, data['Glucose'].mean())
data['Insulin'] = data['Insulin'].replace(0, data['Insulin'].mean())
data['SkinThickness'] = data['SkinThickness'].replace(0, data['SkinThickness'].mean())

# print(data.describe())

# Outliers inn some columns
fig, ax = plt.subplots(figsize = (15, 19))
sns.boxplot(data=data, width=0.5, ax=ax, fliersize=3)
# plt.show()
data.head()

# Dependent and independent features
x = data.drop(columns=['Outcome']) # All reaming col into indep
y = data['Outcome'] # Dependent

# Separate dataset into train and test
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=0)
x_train.shape, x_test.shape

# Standard scaling - Standardization
import pickle
def scaler_standard(x_train, x_test):
    #Scaling the data
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    
    #Saving the  model into file 
    with open('Model/standardScalar.pkl', 'wb') as file:
     pickle.dump(scaler,file)
    
    return x_train_scaled, x_test_scaled
x_train_scaled, x_test_scaled = scaler_standard(x_train, x_test)
# print(x_train_scaled)

log_reg = LogisticRegression()
log_reg.fit(x_train_scaled, y_train)

# Hyperparameter tuning
#GridSearch CV
from sklearn.model_selection import GridSearchCV
import warnings
warnings.filterwarnings('ignore')
# parameter grid
parameters = {
    'penalty' : ['l1', 'l2'],
    'C' : np.logspace(-3, 3, 7),
    'solver' : ['newton-cg', 'lbfgs', 'liblinear'],
} 

logreg = LogisticRegression()
clf = GridSearchCV(logreg,#model
                   param_grid=parameters, # hyperparameters
                   scoring='accuracy',#metric for scoring
                   cv=10# number of folds
                   )
clf.fit(x_train_scaled, y_train)
clf.best_params_
clf.best_score_

y_pred = clf.predict(x_test_scaled)
# accuracy = accuracy_score(y_test, y_pred)
conf_mat = confusion_matrix(y_test, y_pred)
conf_mat
true_positive = conf_mat[0][0]
false_positive = conf_mat[0][1] 
false_negative = conf_mat[1][0] 
true_negative = conf_mat[0][0] 

accuracy = (true_positive + true_negative)/(true_positive + false_positive + true_negative + false_negative)
accuracy
precision = true_positive / (true_positive + false_positive)
precision
recall = true_positive/ (true_positive + false_negative)
recall

f1_score = 2 * (recall * precision) / (recall * precision)
f1_score

with open('Model/modelforpredection.pkl','wb') as file:
    pickle.dump(clf, file)
