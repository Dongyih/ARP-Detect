from core.threshold import threshold_from_fpr
import numpy as np
import pandas as pd

if __name__ == "__main__":
    thre = np.zeros((44, 4))
    fpr_list = [0.05, 0.10, 0.20, 0.30]
    for item in range(22,33):
        for j in range(4):
            item=int(item)
            target_fpr=fpr_list[j]
            x_known = pd.read_csv(f"/mnt/project/dongyihan/ARPL_improve/log/3/train/results/scores_csv/final_x_known.csv", header=None, skiprows=1)
            x_known = x_known[0].to_list()
            x_unknown = pd.read_csv(f"/mnt/project/dongyihan/ARPL_improve/log/3/train/results/scores_csv/final_x_unknown.csv", header=None, skiprows=1)
            x_unknown = x_unknown[0].to_list()
            
            # 调用 threshold_from_fpr 计算实际 FPR、TPR 和 threshold
            threshold,res= threshold_from_fpr(x_known, x_unknown, target_fpr)
            thre[4*item+j-88] = [item, target_fpr,res["TPR"], threshold]
    
    df = pd.DataFrame(thre, columns=["item", "FPR", "TPR", "threshold"])
    df.to_csv("/mnt/project/dongyihan/ARPL_improve/threshold.csv", index=False)