# API reference

Every public function and class of `mlx_cluster`. The [Sparse matrix
multiplication](sparse.md) guide explains the conventions and performance of
the SpMM functions.

## Random walks and sampling

::: mlx_cluster.random_walk

::: mlx_cluster.rejection_sampling

::: mlx_cluster.neighbor_sample

::: mlx_cluster.temporal_neighbor_sample

::: mlx_cluster.TemporalSamplerOutput

## Heterogeneous graphs

::: mlx_cluster.hetero_neighbor_sample

::: mlx_cluster.HeteroSamplerOutput
    options:
      members: false

::: mlx_cluster.build_metapath_csr

::: mlx_cluster.metapath_random_walk

::: mlx_cluster.metapath_node_types

::: mlx_cluster.MetaPathCSR
    options:
      members: false

## Point clouds

::: mlx_cluster.radius_cell_list

## Sparse matrix multiplication

::: mlx_cluster.spmm_coo

::: mlx_cluster.spmm_csr

::: mlx_cluster.coo_to_csr

::: mlx_cluster.sddmm

::: mlx_cluster.edge_scores

::: mlx_cluster.gatv2_scores

::: mlx_cluster.build_long_rows

::: mlx_cluster.CSR
    options:
      members: false

::: mlx_cluster.CSRTranspose
    options:
      members: false

::: mlx_cluster.LongRows
    options:
      members: false
