# Rolling Stones Spotify Song Clustering Report

## Data quality

The raw dataset contains 1610 tracks. The cleaned dataset retains 1610 tracks after removing the exported index column, trimming text fields, converting release dates, and validating numeric audio features. No rows were removed for missing audio features.

## Album recommendation logic

Popular songs were defined as tracks with Spotify popularity score of at least 70. Albums were ranked first by the number of popular tracks and then by average popularity. The two strongest recommendations are:

| album                         |   average_popularity |   popular_track_count |   max_popularity |
|:------------------------------|---------------------:|----------------------:|-----------------:|
| Some Girls                    |                48.1  |                     1 |               72 |
| Tattoo You (2009 Re-Mastered) |                46.45 |                     1 |               76 |

## Popularity relationships

The strongest positive correlations with popularity are:

| feature      |   correlation_with_popularity |
|:-------------|------------------------------:|
| loudness     |                     0.156323  |
| danceability |                     0.141205  |
| acousticness |                     0.108046  |
| duration_ms  |                     0.0741019 |

The strongest negative correlations are:

| feature     |   correlation_with_popularity |
|:------------|------------------------------:|
| tempo       |                    -0.0610611 |
| speechiness |                    -0.136745  |
| liveness    |                    -0.205845  |

These relationships are weak to moderate, so they should be interpreted as exploratory patterns rather than causal effects.

## Dimensionality reduction

Principal component analysis was used to project the standardized audio features into two dimensions for visualization. The first two components explain approximately 42.8% of the total variance. This is useful for plotting and interpreting broad song groups, but it does not retain all variation in the original feature space.

## Cluster selection

K-Means was evaluated from 2 to 8 clusters using inertia and silhouette score. The highest silhouette score occurs at k=2, but this project uses k=4 for the final segmentation because it creates more interpretable cohorts for recommendation use while still following the elbow curve. This is a business-interpretability choice rather than a claim that the songs are naturally separated into exactly four groups.

Cluster metrics:

|   k |   inertia |   silhouette_score |
|----:|----------:|-------------------:|
|   2 |  14209.9  |           0.186883 |
|   3 |  12687.5  |           0.158028 |
|   4 |  11776    |           0.145375 |
|   5 |  11061.4  |           0.144443 |
|   6 |  10417.9  |           0.139002 |
|   7 |   9884.22 |           0.137818 |
|   8 |   9392.68 |           0.14586  |

## Cluster profiles

|   cluster |   track_count |   acousticness |   danceability |   energy |   instrumentalness |   liveness |   loudness |   speechiness |   tempo |   valence |   popularity |   duration_ms |
|----------:|--------------:|---------------:|---------------:|---------:|-------------------:|-----------:|-----------:|--------------:|--------:|----------:|-------------:|--------------:|
|         0 |           362 |          0.212 |          0.59  |    0.669 |              0.183 |      0.233 |     -9.878 |         0.048 | 122.648 |     0.756 |       15.061 |        187121 |
|         1 |           422 |          0.19  |          0.522 |    0.879 |              0.221 |      0.373 |     -4.995 |         0.052 | 123.777 |     0.748 |       27.756 |        244226 |
|         2 |           281 |          0.51  |          0.454 |    0.564 |              0.075 |      0.324 |     -9.102 |         0.047 | 110.497 |     0.393 |       25.178 |        273125 |
|         3 |           545 |          0.189 |          0.355 |    0.925 |              0.154 |      0.842 |     -5.473 |         0.109 | 138.184 |     0.436 |       16.934 |        307168 |

## Practical interpretation

The clusters can be used as song cohorts for recommendation or playlist design. For example, users who engage with high-energy and loud tracks can be recommended songs from the same high-energy cohort, while users who prefer acoustic or lower-intensity tracks can be routed toward the more acoustic cohort.

## Recommended next steps

1. Validate clusters using listener behavior, such as skips, saves, playlist additions, or repeat listens.
2. Avoid relying only on popularity because it is affected by release timing, catalog availability, marketing, and listener exposure.
3. Test additional clustering methods such as Gaussian Mixture Models or hierarchical clustering.
4. Add artist-level, album-era, lyric, and user-interaction features if available.
