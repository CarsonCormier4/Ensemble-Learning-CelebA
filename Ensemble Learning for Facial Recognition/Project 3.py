#Carson Cormier
#7843469
#ww23iu@brocku.ca
#COSC 3P96
#Project 3: Ensemble Learning for Robust Facial Attribute Classification


import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from math import log2




#Load CelebA attributes to predict "Smiling"
#Split into train/val/test (70/15/15)
def loadCelebA(attributeFile,targetAttribute="Smiling",maxSamples=10000):

    #Read file
    with open(attributeFile,"r") as f:
        lines=f.readlines()

    #Get attribut names and index of targeting
    attributeNames=lines[1].strip().split()
    targetIndex=attributeNames.index(targetAttribute)
    allFeats=[]
    allLbls=[]

    #Loop through dataset
    for line in lines[2:2+maxSamples]:
        parts=line.strip().split()

        #Convert -1/1 to 0/1
        vals=[1 if int(v)==1 else 0 for v in parts[1:]]

        #Remove target from features to avoid cheating
        featuresNoTarget=vals[:targetIndex]+vals[targetIndex+1:]
        allFeats.append(featuresNoTarget)
        allLbls.append(vals[targetIndex])


    #Covert to numpy arrays
    X=np.array(allFeats)
    y=np.array(allLbls)

    #Shuffle before splitting
    indices=np.arange(len(y))
    np.random.shuffle(indices)
    X=X[indices]
    y=y[indices]

    #Split data (70% train, 15% val, 15% test)
    n=len(y)
    nTrain=int(n*0.70)
    nVal=int(n*0.15)
    XTrain=X[:nTrain]
    yTrain=y[:nTrain]
    XVal=X[nTrain:nTrain+nVal]
    yVal=y[nTrain:nTrain+nVal]
    XTest=X[nTrain+nVal:]
    yTest=y[nTrain+nVal:]


    return XTrain,yTrain,XVal,yVal,XTest,yTest




#Metrics
#Calculates accuracy (tp+tn/ti)
def accuracy(yTrue,yPred):
    correct=0
    for t,p in zip(yTrue,yPred):
        if t==p:
            correct+=1
    return correct/len(yTrue)


#Calculates precision tp/tp+fp
def precision(yTrue,yPred):
    tp=0
    fp=0
    for t,p in zip(yTrue,yPred):
        if p==1 and t==1:
            tp+=1
        elif p==1 and t==0:
            fp+=1
    if tp+fp==0:
        return 0.0
    return tp/(tp+fp)



#Calcs recall (tp/tp+fn)
def recall(yTrue,yPred):
    tp=0
    fn=0
    for t,p in zip(yTrue,yPred):
        if t==1 and p==1:
            tp+=1
        elif t==1 and p==0:
            fn+=1
    if tp+fn==0:
        return 0.0
    return tp/(tp+fn)


#Calcs f1-score (2(pxr / p+r))
def f1(yTrue,yPred):
    p=precision(yTrue, yPred)
    r=recall(yTrue,yPred)
    if p+r==0:
        return 0.0
    return 2*p*r/(p+r)

#Builds confusion matrix
def confusionMatrix(yTrue,yPred):
    tn,fp,fn,tp=0,0,0,0
    for t,p in zip(yTrue,yPred):
        if t==0 and p==0:tn+=1
        elif t==0 and p==1:fp+=1
        elif t==1 and p==0:fn+=1
        elif t==1 and p==1:tp+=1
    return [[tn,fp],[fn,tp]]


#Prints metrics
def printMetrics(name,yTrue,yPred):
    print("")
    print(name)
    print(f" Accuracy: {accuracy(yTrue,yPred):.4f}")
    print(f" Precision: {precision(yTrue,yPred):.4f}")
    print(f" Recall: {recall(yTrue,yPred):.4f}")
    print(f" F1 Score: {f1(yTrue,yPred):.4f}")
    cm=confusionMatrix(yTrue,yPred)
    print(f" Confusion Matrix:")


    print(f" -------------------")
    print(f" | TN={cm[0][0]} | FP={cm[0][1]} |")
    print(f" -------------------")
    print(f" | FN={cm[1][0]} | TP={cm[1][1]} |")
    print(f" -------------------")




#Decision tree

#Calculates entropy
def entropy(y):
    if len(y)==0:
        return 0.0
    counts=Counter(y)
    h=0.0
    for count in counts.values():
        p=count/len(y)
        if p>0:
            h-=p*log2(p)
    return h


#Calcs entropy with sample weights (AdaBoost)
def weightedEntropy(y,weights):
    total=weights.sum()
    if total==0:
        return 0.0
    h=0.0
    for label in set(y):
        mask=(np.array(y)==label)
        p=weights[mask].sum()/total
        if p>0:
            h-=p*log2(p)
    return h

#Calcs info gain with weights for boosting
def weightedInfoGain(y,weights,leftMask,rightMask):
    total=weights.sum()
    if total==0:
        return 0.0
    wLeft=weights[leftMask].sum()/total
    wRight=weights[rightMask].sum()/total
    parentH=weightedEntropy(y, weights)
    leftH=weightedEntropy(y[leftMask],weights[leftMask])
    rightH=weightedEntropy(y[rightMask],weights[rightMask])
    return parentH-(wLeft*leftH+wRight*rightH)


#Returns the most common class
def majorityVote(y):
    return Counter(y).most_common(1)[0][0]


#Sum the weights for each class, highest total weight is returned
def weightedMajorityVote(y,weights):
    classWeights={}
    for label, w in zip(y,weights):
        classWeights[label]=classWeights.get(label,0.0)+w
    return max(classWeights,key=classWeights.get)



#Single node in decision tree
class Node:


    #Create a node w no split or value
    def __init__(self):
        self.feature=None
        self.left=None
        self.right=None
        self.value=None

    #Check if node is a leaf
    def isLeaf(self):
        return self.value is not None


#Decision tree built with weighted info gain
class DecisionTree:

    #Initialize tree values
    def __init__(self,maxDepth=5):
        self.maxDepth=maxDepth
        self.root=None


    ##Train the tree, weights are optional
    def fit(self,X,y,weights=None):
        if weights is None:
            weights=np.ones(len(y))/len(y)
        self.root=self.build(X,y,weights, depth=0)




    #Recusrively build tree
    def build(self,X,y,weights,depth):
        node=Node()

        #Stop if max depth, all labels same, or not enough samples
        if depth>=self.maxDepth or len(set(y))==1 or len(y)<2:
            node.value=weightedMajorityVote(y,weights)
            return node

        #Find feature with the largest weighted information gain by splitting on 0/1 vals
        bestFeat=None
        bestIg=-1
        for featIndex in range(X.shape[1]):
            leftMask=X[:,featIndex]==0
            rightMask=X[:,featIndex]==1
            ig=weightedInfoGain(y,weights, leftMask,rightMask)
            if ig>bestIg:
                bestIg=ig
                bestFeat=featIndex

        #Ff no splits exists, make a leaf
        if bestFeat is None or bestIg<=0:
            node.value=weightedMajorityVote(y,weights)
            return node


        #Split on best feature and recurse on each side
        node.feature=bestFeat
        leftMask=X[:,bestFeat]==0
        rightMask=X[:,bestFeat]==1
        node.left=self.build(X[leftMask],y[leftMask],weights[leftMask],depth+1)
        node.right=self.build(X[rightMask],y[rightMask],weights[rightMask],depth+1)
        return node



    #Traverse tree for 1 sample
    def predictOne(self,x,node):
        if node.isLeaf():
            return node.value
        if x[node.feature]== 0:
            return self.predictOne(x,node.left)
        else:
            return self.predictOne(x,node.right)

    #Run predictOne on every sample
    def predict(self,X):
        preds=[]
        for x in X:
            preds.append(self.predictOne(x,self.root))
        return np.array(preds)


#Random forest, trains many trees on random bootstrap samples and majority votes
class RandomForest:

    #Initialize forest
    def __init__(self,nTrees=50,maxDepth=5):
        self.nTrees=nTrees
        self.maxDepth=maxDepth
        self.trees=[]
        self.featSubsets=[]

    #Sample n rows with replacement
    def bootstrap(self,X,y):
        n=X.shape[0]
        indices=[]
        for _ in range(n):
            indices.append(np.random.randint(0,n))
        indices=np.array(indices)
        return X[indices],y[indices]


    #Train all trees
    def fit(self,X,y):
        self.trees=[]
        self.featSubsets=[]
        nFeats=X.shape[1]
        #k=max(1,int(np.sqrt(nFeats)))
        k=max(1,nFeats//2)

        #Build and train each tree in the forest
        for i in range(self.nTrees):
            featSubset=np.random.choice(nFeats,size=k, replace=False)
            self.featSubsets.append(featSubset)
            XBoot,yBoot=self.bootstrap(X[:,featSubset],y)
            tree=DecisionTree(maxDepth=self.maxDepth)
            tree.fit(XBoot,yBoot)
            self.trees.append(tree)


    #Get predictions from forest
    def predict(self,X):
        allPreds=[]

        #Get predictions from each tree
        for tree,featSubset in zip(self.trees,self.featSubsets):
            allPreds.append(tree.predict(X[:,featSubset]))
        allPreds=np.array(allPreds)

        #Majority vote for all trees for each sample
        finalPreds=[]
        for j in range(allPreds.shape[1]):
            votes=allPreds[:,j]
            finalPreds.append(majorityVote(votes))

        #Returns final predictions
        return np.array(finalPreds)





#AdaBoost, train stumps one at a time, focusing on what the last one got wrong
class AdaBoost:

    #Initialize
    def __init__(self, nEstimators=50):
        self.nEstimators=nEstimators
        self.stumps=[]
        self.alphas=[]


    #Train stumps
    def fit(self,X,y):
        n=X.shape[0]

        #AdaBoost needs -1/1 labels (convert 0/1 -> -1/1)
        ySigned=np.where(y==1,1.0,-1.0)

        #Start with equal weights
        weights=np.ones(n)/n
        self.stumps=[]
        self.alphas=[]


        #Pass weights into stump so it uses weighted entropy
        for t in range(self.nEstimators):
            stump=DecisionTree(maxDepth=1)
            stump.fit(X,y,weights=weights)

            #Get predictions on the full training set
            rawPreds=stump.predict(X)
            predsSigned=np.where(rawPreds==1,1.0,-1.0)

            #Weighted error
            wrong=(predsSigned!=ySigned).astype(float)
            err=float(np.dot(weights,wrong))

            #Avoid log(0)
            err=max(1e-10,min(err,1- 1e-10))

            #How much to trust this stump (higher alpha=higher trust=lower error)
            alpha=0.5*np.log((1-err)/err)

            #Update weights
            weights=weights*np.exp(-alpha*ySigned*predsSigned)
            weights=weights/weights.sum()
            self.stumps.append(stump)
            self.alphas.append(alpha)



    #Weighted vote of all stumps
    def predict(self,X):
        total=np.zeros(X.shape[0])
        for stump,alpha in zip(self.stumps,self.alphas):
            rawPreds=stump.predict(X)
            predsSigned=np.where(rawPreds==1,1.0,-1.0)
            total+=alpha*predsSigned

        #Sign of total gives final prediction
        return (total>=0).astype(int)



#Plots
#Bar chart of metrics for each model
def plotMetricsComparison(results):
    models=list(results.keys())
    metrics=["accuracy","precision","recall","f1"]
    colors=["steelblue","tomato","seagreen","orchid"]
    x=np.arange(len(models))
    width=0.18 #Bar width
    fig,ax=plt.subplots(figsize=(10,6))
    for i,(metric,color) in enumerate(zip(metrics,colors)):
        vals=[results[m][metric] for m in models]

        #Offseet bars so they dont overlap
        ax.bar(x+i*width,vals,width,label=metric.capitalize(),color=color)

    #Center tick labels under the group of bars
    ax.set_xticks(x+width*1.5)

    ax.set_xticklabels(models,fontsize=12)
    ax.set_ylim(0,1.1)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison: Accuracy / Precision / Recall / F1")
    ax.legend()
    plt.tight_layout()
    plt.savefig("MetricsComparison.png",dpi=150)
    print("Saved: MetricsComparison.png")




#Confusion matrices for all models side by side
def plotConfusionMatrices(resultsCm):
    fig,axes=plt.subplots(1,3,figsize=(13,4))

    for ax,(name,cm) in zip(axes,resultsCm.items()):
        ax.imshow(cm,cmap="Blues") #Darker=higher count
        ax.set_title(name,fontsize=12)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticks([0,1]); ax.set_xticklabels(["Not Smiling","Smiling"])
        ax.set_yticks([0,1]); ax.set_yticklabels(["Not Smiling","Smiling"])

        #Prints the counts on each cell
        for i in range(2):
            for j in range(2):
                ax.text(j,i,str(cm[i][j]),ha="center",va="center",color="black", fontsize=13,fontweight="bold")
    plt.suptitle("Confusion Matrices (Test Set)",fontsize=13)
    plt.tight_layout()
    plt.savefig("ConfusionMatrices.png",dpi=150)
    print("Saved: ConfusionMatrices.png")



#Train vs val accuracy per model (big gap=overfitting)
def plotTrainValAccuracy(modelNames,trainAccs,valAccs):
    x=np.arange(len(modelNames))
    width=0.3
    fig,ax=plt.subplots(figsize=(8, 5))
    #Offset bars left and right so train and val are side by side
    ax.bar(x-width/2,trainAccs,width,label="Train Accuracy",color="steelblue")
    ax.bar(x+width/2,valAccs,width,label="Val Accuracy",color="tomato")
    ax.set_xticks(x)
    ax.set_xticklabels(modelNames, fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Accuracy")
    ax.set_title("Training vs Validation Accuracy\n(gap indicates overfitting)")
    ax.legend()
    plt.tight_layout()
    plt.savefig("TrainValAccuracy.png", dpi=150)
    print("Saved: TrainValAccuracy.png")


#Forest error curve plot (error should drop as trees are added)
def plotRfErrorCurve(rfModel,XTest,yTest):
    errors=[]
    for n in range(1,len(rfModel.trees)+1):

        #Use first n trees and majority vote
        allPreds=[]
        for i in range(n):
            allPreds.append(rfModel.trees[i].predict(XTest[:,rfModel.featSubsets[i]]))
        allPreds=np.array(allPreds)
        votes=[]
        for j in range(allPreds.shape[1]):
            votes.append(majorityVote(allPreds[:,j]))
        errors.append(1-accuracy(yTest,votes))
    plt.figure(figsize=(8,5))
    plt.plot(range(1,len(errors)+1),errors,color="steelblue",linewidth=2)
    plt.xlabel("Number of Trees")
    plt.ylabel("Test Error")
    plt.title("Random Forest: Test Error vs Number of Trees\n(variance reduction via bagging)")
    plt.tight_layout()
    plt.savefig("RfErrorCurve.png",dpi=150)
    print("Saved: RfErrorCurve.png")


#Adaboost error plot (drops as boosting corrects mistakes)
def plotAdaboostErrorCurve(adaModel,XTest,yTest):
    errors=[]

    #Running weighted sum of stump predictions
    total=np.zeros(XTest.shape[0])
    for stump,alpha in zip(adaModel.stumps,adaModel.alphas):
        raw=stump.predict(XTest)

        #Convert to -1/1
        signed=np.where(raw==1,1.0,-1.0)

        #Add stump weighted by its confidence
        total+=alpha*signed

        #Curr prediction after this round
        roundPreds=(total>=0).astype(int)

        errors.append(1-accuracy(yTest,roundPreds))
    plt.figure(figsize=(8,5))
    plt.plot(range(1,len(errors)+1),errors,color="tomato",linewidth=2)
    plt.xlabel("Number of Stumps")
    plt.ylabel("Test Error")
    plt.title("AdaBoost: Test Error vs Number of Stumps\n(each round focuses on harder examples)")
    plt.tight_layout()
    plt.savefig("AdaboostErrorCurve.png", dpi=150)
    print("Saved: AdaboostErrorCurve.png")



#How much each stump contributes to the final prediction per round
def plotAdaboostAlphas(adaModel):
    plt.figure(figsize=(8,4))
    plt.plot(range(1,len(adaModel.alphas)+1),adaModel.alphas,color="darkorange",linewidth=2)
    plt.xlabel("Round")
    plt.ylabel("Alpha (stump weight)")
    plt.title("AdaBoost: Stump Weights Over Rounds\n(higher alpha = stump is more reliable)")
    plt.tight_layout()
    plt.savefig("AdaboostAlphas.png", dpi=150)
    print("Saved: AdaboostAlphas.png")




#Main

if __name__=="__main__":
    np.random.seed(42)

    #Load data
    attrFile="list_attr_celeba.txt"
    targetAttr="Smiling"
    maxSamples=10000
    XTrain,yTrain,XVal,yVal,XTest,yTest=loadCelebA(attrFile,targetAttr,maxSamples)

    #Print data to run
    print(f"Train: {XTrain.shape}  Val: {XVal.shape}  Test: {XTest.shape}")


    #Train all models
    dt=DecisionTree(maxDepth=5)
    dt.fit(XTrain,yTrain)
    rf=RandomForest(nTrees=50,maxDepth=5)
    rf.fit(XTrain,yTrain)
    ada=AdaBoost(nEstimators=50)
    ada.fit(XTrain,yTrain)

    #Evaluate on test set
    dtPreds=dt.predict(XTest)
    rfPreds=rf.predict(XTest)
    adaPreds=ada.predict(XTest)
    printMetrics("Decision Tree (depth=5)",yTest,dtPreds)
    printMetrics("Random Forest (50 trees)",yTest,rfPreds)
    printMetrics("AdaBoost (50 stumps)",yTest,adaPreds)


    #Train vs val accuracy to check for overfitting
    modelNames=["Decision Tree","Random Forest","AdaBoost"]
    trainAccs=[accuracy(yTrain,dt.predict(XTrain)),accuracy(yTrain,rf.predict(XTrain)),accuracy(yTrain,ada.predict(XTrain))]
    valAccs=[accuracy(yVal,dt.predict(XVal)),accuracy(yVal,rf.predict(XVal)),accuracy(yVal,ada.predict(XVal))]
    print("\nTrain vs Validation Accuracy:")
    for name,tr,va in zip(modelNames,trainAccs,valAccs):
        print(f" {name}:  Train={tr:.4f}  Val={va:.4f}")


    #Collect results for plots
    results = {
        "Decision Tree":{"accuracy":accuracy(yTest,dtPreds),"precision":precision(yTest,dtPreds),"recall":recall(yTest,dtPreds),"f1":f1(yTest,dtPreds)},
        "Random Forest":{"accuracy":accuracy(yTest,rfPreds),"precision":precision(yTest,rfPreds),"recall":recall(yTest,rfPreds),"f1":f1(yTest,rfPreds)},
        "AdaBoost":{"accuracy":accuracy(yTest,adaPreds),"precision":precision(yTest,adaPreds),"recall":recall(yTest,adaPreds),"f1":f1(yTest,adaPreds)}
    }

    resultsCm={
        "Decision Tree":confusionMatrix(yTest,dtPreds),"Random Forest":confusionMatrix(yTest,rfPreds),"AdaBoost":confusionMatrix(yTest,adaPreds)
    }

    #Generate all plots
    print("")
    plotMetricsComparison(results)
    plotConfusionMatrices(resultsCm)
    plotTrainValAccuracy(modelNames,trainAccs,valAccs)
    plotRfErrorCurve(rf,XTest,yTest)
    plotAdaboostErrorCurve(ada,XTest,yTest)
    plotAdaboostAlphas(ada)

