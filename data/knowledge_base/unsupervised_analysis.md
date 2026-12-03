# Unsupervised Network Behaviour Analysis

Unsupervised learning identifies structure and unusual patterns without requiring labelled attack examples.

Isolation Forest:
Isolation Forest detects observations that are easier to isolate through random feature splits. Its anomaly score represents relative unusualness under the trained model. It does not establish whether an observation is malicious.

DBSCAN:
DBSCAN groups observations based on density. Points that do not belong to sufficiently dense regions can be marked as noise with label -1.

K-Means:
K-Means partitions observations into a predefined number of clusters. Cluster IDs are arbitrary identifiers and do not represent attack categories.

PCA:
Principal Component Analysis transforms features into a lower-dimensional representation while retaining as much variance as possible.

Evaluation:
Silhouette score, Davies-Bouldin score, and Calinski-Harabasz score measure aspects of clustering structure. They do not measure attack detection accuracy when ground-truth labels are unavailable.

Important interpretation rule:
An anomaly is a candidate for investigation, not proof of malicious activity. Results must be interpreted using network context and supporting evidence.