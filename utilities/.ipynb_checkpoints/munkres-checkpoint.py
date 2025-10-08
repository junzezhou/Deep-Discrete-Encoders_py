# utilities/munkres.py
import math
import numpy as np

def munkres(costMat):
    """
    Hungarian (Munkres) algorithm for Linear Assignment with partial assignment support.

    Parameters
    ----------
    costMat : np.ndarray of shape (m, n)
        costMat[i, j] 是将第 i 个 worker 分配到第 j 个 job 的代价。
        允许出现 np.inf / np.nan（表示不可分配）。

    Returns
    -------
    assignment : np.ndarray, shape (m,)
        每一行对应一个 1-based 的列索引；若该行无法分配则为 0（与 MATLAB 版一致）。
    cost : float
        已分配项的总代价之和（部分分配只计入已分配的那部分）。
    """
    C = np.asarray(costMat, dtype=float)
    m, n = C.shape
    assignment = np.zeros(m, dtype=int)
    cost = 0.0

    # -------- 预处理：标记有效单元并将无效单元替换为大数 --------
    validMat = (~np.isnan(C)) & np.isfinite(C)
    valid_any = validMat.any()
    if not valid_any:
        return assignment, 0.0

    s = C[validMat].sum()
    if not np.isfinite(s) or s <= 0:
        s = 1.0
    bigM = 10.0 ** (math.ceil(math.log10(s)) + 1)  # 和原始 MATLAB 计算方式一致
    C = C.copy()
    C[~validMat] = bigM

    validCol = validMat.any(axis=0)
    validRow = validMat.any(axis=1)
    rowIdx = np.where(validRow)[0]
    colIdx = np.where(validCol)[0]
    nRows = rowIdx.size
    nCols = colIdx.size
    n_square = max(nRows, nCols)
    if n_square == 0:
        return assignment, 0.0

    maxv = 10.0 * np.max(C[validMat])
    dMat = np.full((n_square, n_square), maxv, dtype=float)
    # 取出有效子矩阵，放到左上角
    dMat[:nRows, :nCols] = C[np.ix_(validRow, validCol)]

    # ------------------- Munkres 主体算法 -------------------
    # STEP 1: 行最小化，然后列最小化（以“势”向量的形式保存）
    minR = dMat.min(axis=1)
    d_minus_row = dMat - minR[:, None]
    minC = d_minus_row.min(axis=0)

    # STEP 2: 初始打星（贪心地在等式零处打星）
    zP = dMat == (minR[:, None] + minC[None, :])
    ## MARK: float tolerance
    # zP = np.isclose(dMat, minR[:,None] + minC[None,:], atol=1e-12)
    starZ = -np.ones(n_square, dtype=int)  # 每行的“打星列”；-1 表示无
    Z = zP.copy()
    while Z.any():
        r, c = np.argwhere(Z)[0]
        starZ[r] = c
        Z[r, :] = False
        Z[:, c] = False

    # 迭代：直到每行都有星（得到完备匹配），或不可能完备则退出后返回部分匹配
    while True:
        if np.all(starZ >= 0):
            break  # 已有 n_square 颗星

        coverColumn = np.zeros(n_square, dtype=bool)
        cols_with_star = starZ[starZ >= 0]
        coverColumn[cols_with_star] = True
        coverRow = np.zeros(n_square, dtype=bool)
        primeZ = -np.ones(n_square, dtype=int)  # 每行的“打勾列”；-1 表示无

        # 预计算当前未覆盖零的位置（等式零）
        def uncovered_zero_indices():
            rmask = ~coverRow
            cmask = ~coverColumn
            if not rmask.any() or not cmask.any():
                return np.array([], dtype=int), np.array([], dtype=int)
            sub = dMat[np.ix_(rmask, cmask)]
            eq = (sub == (minR[rmask, None] + minC[cmask][None, :]))
            rr, cc = np.where(eq)
            r_all = np.where(rmask)[0][rr]
            c_all = np.where(cmask)[0][cc]
            return r_all, c_all

        rIdx, cIdx = uncovered_zero_indices()

        # STEP 4 & 6：寻找未覆盖零并打勾；若行无星则进入 STEP 5；否则覆盖该行并取消覆盖对应星列；若无零则调整势（STEP 6）
        while True:
            Step = 6
            while rIdx.size > 0:
                uZr, uZc = rIdx[0], cIdx[0]
                primeZ[uZr] = uZc
                stz = starZ[uZr]
                if stz < 0:
                    Step = 5
                    break  # 进入增广路径
                # 覆盖该行，取消覆盖“该行的星所在列”
                coverRow[uZr] = True
                coverColumn[stz] = False
                # 移除当前行的候选零
                mask = (rIdx != uZr)
                rIdx, cIdx = rIdx[mask], cIdx[mask]
                # 新暴露出来列 stz 中的“等式零”加入候选
                rmask = ~coverRow
                if rmask.any():
                    z = (dMat[np.ix_(rmask, [stz])].ravel() ==
                         (minR[rmask] + minC[stz]))
                    if np.any(z):
                        r_new = np.where(rmask)[0][z]
                        rIdx = np.concatenate([rIdx, r_new])
                        cIdx = np.concatenate([cIdx, np.full(r_new.size, stz, dtype=int)])
            if Step == 6:
                # STEP 6：调整未覆盖元素，使新的等式零出现
                rmask = ~coverRow
                cmask = ~coverColumn
                if not rmask.any() or not cmask.any():
                    break  # 无法再增广，跳出去做部分匹配
                sub = dMat[np.ix_(rmask, cmask)]
                resid = sub - (minR[rmask, None] + minC[cmask][None, :])
                minval = resid.min()
                # 更新势
                minC[cmask] += minval
                minR[coverRow] -= minval
                # 重新计算未覆盖零
                rIdx, cIdx = uncovered_zero_indices()
                continue
            else:
                # STEP 5：沿勾-星交替路径增广
                # 初始未覆盖打勾零
                uZr_path, uZc_path = uZr, uZc
                # 在该列找到已打星的行
                rows_with_star_in_col = np.where(starZ == uZc_path)[0]
                starZ[uZr_path] = uZc_path
                while rows_with_star_in_col.size > 0:
                    r1 = rows_with_star_in_col[0]
                    starZ[r1] = -1
                    uZc_path = primeZ[r1]
                    uZr_path = r1
                    rows_with_star_in_col = np.where(starZ == uZc_path)[0]
                    starZ[uZr_path] = uZc_path
                # 跳出 STEP 4/6 循环，回到 STEP 3
                break

        # 若无法增广且也未形成完备匹配，则继续外层 while 循环重新覆盖列并尝试
        # （逻辑上已在上面处理）

        # 外层 while 会检查是否已完备

    # ------------------- 回映射到原矩阵并计算结果 -------------------
    starZ = starZ[:nRows]  # 只保留有效行
    vmask = starZ < nCols  # 仅那些落在有效列范围内的匹配
    assignment[rowIdx[vmask]] = colIdx[starZ[vmask]]  # 0-based

    # 对于落在非法单元（原始为 NaN/Inf）的匹配置零（保险起见）
    pos_rows = np.where(assignment >= 0)[0]
    pos_cols0 = assignment[pos_rows] - 1
    ok = validMat[pos_rows, pos_cols0]
    assignment[pos_rows[~ok]] = -1

    # 计算成本
    pos_rows = np.where(assignment >= 0)[0]
    if pos_rows.size > 0:
        pos_cols0 = assignment[pos_rows]
        cost = float(C[pos_rows, pos_cols0].sum())
    else:
        cost = 0.0

    return assignment, cost
