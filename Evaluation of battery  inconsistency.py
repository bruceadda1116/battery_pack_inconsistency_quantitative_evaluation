import os
import time
import pandas as pd
import numpy as np
import networkx as nx
from sklearn.metrics.pairwise import euclidean_distances
from concurrent.futures import ProcessPoolExecutor, as_completed

GLOBAL_SIGMA = 0.4617
WEIGHTS = {'N_R0': 0.358, 'N_Drop': 0.305, 'N_DTW': 0.337}


def otsu_1d_threshold(scores):
    sorted_scores = np.sort(scores)
    N = len(scores)
    best_threshold, best_variance = 0, -1
    for i in range(1, N):
        t = (sorted_scores[i - 1] + sorted_scores[i]) / 2.0
        w0, w1 = i / N, (N - i) / N
        mu0, mu1 = np.mean(sorted_scores[:i]), np.mean(sorted_scores[i:])
        variance = w0 * w1 * (mu0 - mu1) ** 2
        if variance > best_variance:
            best_variance, best_threshold = variance, t
    return best_threshold


def process_global_graph(df_coords):
    cell_ids = df_coords.index.values
    N = len(df_coords)
    N_vals = df_coords[['N_R0', 'N_Drop', 'N_DTW']].values
    features_weighted = N_vals * np.sqrt([WEIGHTS['N_R0'], WEIGHTS['N_Drop'], WEIGHTS['N_DTW']])

    D = euclidean_distances(features_weighted)
    W_full = np.exp(-(D ** 2) / (2 * GLOBAL_SIGMA ** 2))
    W_upper = W_full[np.triu_indices(N, k=1)]
    gci_global = np.mean(W_upper) if len(W_upper) > 0 else 1.0

    K = min(max(5, int(0.05 * N)), N - 1)
    knn_mat = np.zeros((N, N), dtype=bool)
    for i in range(N):
        order = np.argsort(D[i])
        order = order[order != i]
        knn_mat[i, order[:K]] = True
    mknn_mat = knn_mat & knn_mat.T

    D_mst = D.copy()
    D_mst[D_mst == 0] = 1e-12
    np.fill_diagonal(D_mst, 0)
    G_dist = nx.from_numpy_array(D_mst)
    mst_edges = nx.minimum_spanning_tree(G_dist, weight='weight').edges()
    mst_mat = np.zeros((N, N), dtype=bool)
    for u, v in mst_edges:
        mst_mat[u, v] = True
        mst_mat[v, u] = True

    topology_mat = mknn_mat | mst_mat
    W_topology = np.zeros((N, N))
    W_topology[topology_mat] = W_full[topology_mat]

    G = nx.from_numpy_array(W_topology)
    try:
        pr_dict = nx.pagerank(G, alpha=0.95, weight='weight', max_iter=1000, tol=1e-6)
        PR_scores = np.array([pr_dict[i] for i in range(N)])
    except Exception:
        PR_scores = np.ones(N) / N

    CV = np.std(PR_scores) / np.mean(PR_scores) if np.mean(PR_scores) > 0 else 0
    if CV <= 0.1:
        core_indices = np.arange(N)
        outlier_indices = np.array([], dtype=int)
    else:
        t_star = otsu_1d_threshold(PR_scores)
        core_indices = np.where(PR_scores > t_star)[0]
        outlier_indices = np.where(PR_scores <= t_star)[0]

        if len(core_indices) > 0:
            core_sub = nx.Graph(topology_mat[np.ix_(core_indices, core_indices)])
            largest_comp = list(max(nx.connected_components(core_sub), key=len))
            true_core_indices = core_indices[largest_comp]
            outlier_indices = np.setdiff1d(np.arange(N), true_core_indices)
            core_indices = true_core_indices

    if len(core_indices) > 0 and len(outlier_indices) > 0:
        core_features_w = features_weighted[core_indices]
        core_size = len(core_indices)
        pending_core = []
        strictly_outliers = []

        for idx in outlier_indices:
            opt_w = features_weighted[idx].reshape(1, -1)
            dists_to_core_nodes = euclidean_distances(opt_w, core_features_w)[0]
            close_points_count = np.sum(dists_to_core_nodes < GLOBAL_SIGMA)

            if close_points_count > (core_size / 2.0):
                pending_core.append(idx)
            else:
                strictly_outliers.append(idx)

        if pending_core:
            core_indices = np.concatenate([core_indices, pending_core]).astype(int)
            outlier_indices = np.array(strictly_outliers, dtype=int)

    if len(core_indices) > 1:
        W_core = W_full[np.ix_(core_indices, core_indices)]
        cci_core = np.mean(W_core[np.triu_indices(len(core_indices), k=1)])
    else:
        cci_core = 1.0

    danger_list = []
    if len(outlier_indices) > 0 and len(core_indices) > 0:
        core_feats = features_weighted[core_indices]
        for idx in outlier_indices:
            dist = np.min(euclidean_distances(features_weighted[idx].reshape(1, -1), core_feats))
            danger_list.append({'id': cell_ids[idx], 'd': dist})
        danger_list.sort(key=lambda x: x['d'], reverse=True)

    return gci_global, cci_core, len(core_indices), danger_list


def process_single_vehicle(ds_id, folder_path, save_folder):
    file_r0 = os.path.join(folder_path, f'N_R0_{ds_id}.csv')
    file_drop = os.path.join(folder_path, f'N_Drop_{ds_id}.csv')
    file_dtw = os.path.join(folder_path, f'N_DTW_{ds_id}.csv')

    if not (os.path.exists(file_r0) and os.path.exists(file_drop) and os.path.exists(file_dtw)):
        return ds_id, False, "Missing feature files"

    try:
        df_r0 = pd.read_csv(file_r0, index_col=0)
        df_drop = pd.read_csv(file_drop, index_col=0)
        df_dtw = pd.read_csv(file_dtw, index_col=0)

        checkpoints = [cp for cp in df_r0.index if cp in df_drop.index and cp in df_dtw.index]
        ds_evaluation_results = []

        for cp in checkpoints:
            coord_df = pd.DataFrame({
                'N_R0': df_r0.loc[cp],
                'N_Drop': df_drop.loc[cp],
                'N_DTW': df_dtw.loc[cp]
            }).dropna()

            if coord_df.empty or len(coord_df) < 3:
                continue

            gci, cci, n_core, dangers = process_global_graph(coord_df)
            core_pct_val = n_core / len(coord_df)

            outlier_id_set = "[" + ", ".join([str(d['id']) for d in dangers]) + "]" if dangers else "None"
            furthest_outlier_id = dangers[0]['id'] if dangers else "None"
            dist_of_furthest_outlier = dangers[0]['d'] if dangers else "None"

            ds_evaluation_results.append({
                'checkpoint': cp,
                'GCI': gci,
                'CCI': cci,
                'CCI-GCI': cci - gci,
                'core_ratio': core_pct_val,
                'outlier_ids': outlier_id_set,
                'farthest_outlier_id': furthest_outlier_id,
                'farthest_distance': dist_of_furthest_outlier
            })

        if ds_evaluation_results:
            df_out = pd.DataFrame(ds_evaluation_results)
            save_path = os.path.join(save_folder, f'eva_{ds_id}.csv')
            df_out.to_csv(save_path, index=False, encoding='utf-8-sig')
            return ds_id, True, f"Processed {len(checkpoints)} checkpoints"
        else:
            return ds_id, False, "No valid checkpoint"
    except Exception as e:
        return ds_id, False, f"Exception: {str(e)}"


def main(input_dir: str, output_dir: str):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output folder: {output_dir}")
    if not os.path.exists(input_dir):
        print(f"Error: input folder {input_dir} not found")
        return

    dataset_ids = set()
    for filename in os.listdir(input_dir):
        if filename.startswith('N_R0_') and filename.endswith('.csv'):
            ds_id = filename.replace('N_R0_', '').replace('.csv', '')
            dataset_ids.add(ds_id)
    dataset_ids = sorted(list(dataset_ids), key=lambda x: (0, int(x)) if x.isdigit() else (1, x))

    if not dataset_ids:
        print("Warning: no valid feature files found.")
        return

    start_time = time.time()
    success_count = 0

    with ProcessPoolExecutor() as executor:
        futures = {
            executor.submit(process_single_vehicle, ds_id, input_dir, output_dir): ds_id
            for ds_id in dataset_ids
        }

        for future in as_completed(futures):
            ds_id = futures[future]
            try:
                processed_id, success, msg = future.result()
                if success:
                    print(f" [√] Vehicle {processed_id:>3} finished | {msg}")
                    success_count += 1
                else:
                    print(f" [!] Vehicle {processed_id:>3} skipped | {msg}")
            except Exception as e:
                print(f" [X] Vehicle {ds_id:>3} crashed | {str(e)}")

    end_time = time.time()
    print(f"  Batch completed. {success_count} evaluation reports generated.")
    print(f"  Total time: {end_time - start_time:.2f} s")

if __name__ == "__main__":
    INPUT_FOLDER = "./features"
    OUTPUT_FOLDER = "./evaluation_result"
    main(INPUT_FOLDER, OUTPUT_FOLDER)