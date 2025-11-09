Readme for Rule based detection-
	LSTM_train.py -
		Loads all .csv network datasets for MAC addresses.

		Scales numeric features and creates sliding windows (window_size=10).

		Trains an LSTM with two prediction heads:

		delta_t_output: predicts timing features (delta_t, timeAllowedtoLive)

		data_output: predicts data-related features ('booleanTrue_num','booleanFalse_num','Length')

		Uses 5-fold split for normal samples (attack==0).

		Saves trained models (*_lstm_model/).

		Computes prediction loss across (for delta_t_output, data_output) full data (normal + attacks).

		Plots loss vs time per attack type for anomaly visualization.

	LSTM_Cluster.py - 
		Loads each dataset and its trained *_lstm_model.

		Builds a latent model by adding 4 dense layers (128→64→32→16).

		Generates latent embeddings for all time windows.

		Applies K-Means clustering (k=5) on embeddings.

		Uses UMAP to project latent space to 2D for visualization.

		Generates attack vs cluster contingency tables.
		
	LSTM_Test.py -
		Loads all LSTM models, latent (*_latent_model) and K-Means (*_kmeans_model.pkl) models.
		Projects test embeddings with UMAP for visual validation.
