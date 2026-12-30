from .utils_contour import *
from .utils_naive import *
from joblib import Parallel, delayed
from tqdm import tqdm
import numpy as np
from scipy.fft import fft
from inspect import signature
from sklearn.decomposition import PCA

class ShapeAlign:
    """
    A class for aligning and analyzing shape contours.
    
    Attributes:
    -----------
    raw_contours : list
        A list of raw input contours as numpy arrays.
    N : int 
        Total number of contours.
    contours : np.ndarray
        Processed contours after interpolation and normalization.
    dft : np.ndarray or None
        Discrete Fourier Transform (DFT) representation of contours, retained if keep_intermediate=True.
    scaled_mft : np.ndarray or None
        Magnitude-scaled feature representation of each contour, retained if keep_intermediate=True.
    selected_features : np.ndarray
        Indices of selected features in scaled_mft.
    shape_embedding : np.ndarray
        Principal Component Analysis (PCA) embedding of selected Fourier features.
    descriptor : np.ndarray
        Computed shape descriptors.
    
    """

    def __init__(self, contours):
        """
        Initializes the ShapeAlign object with raw contours.

        Parameters:
        -----------
        contours : list
            A list of numpy arrays representing raw shape contours.
        """
        self.raw_contours = contours
        self.N = len(contours)
        self.contours = None        
        self.dft = None
        self.scaled_mft = None
        self.selected_features = None
        self.shape_embedding = None
        self.descriptor = None  # Initialize descriptor to avoid undefined variable error

    def __str__(self):
        """
        Returns a string representation of the ShapeAlign object.

        Returns:
        -----------
        str
            Summary of the number of contours and average points per contour.
        """
        s = f"ShapeAlign object\n"
        s += f"Number of contours: {self.N}\n"
        if self.contours is not None:
            s += f"Number of points per contour: {np.mean([c.shape[0] for c in self.contours])}\n"
        return s

    # Functions of contours --------------------------------------------------------------------------------
    
    @staticmethod
    def contour_simple_descriptors(contours, desc=None):
        """
        Computes shape descriptors for each contour in the input list.

        Parameters:
        -----------
        contours : list of numpy.ndarray
            A list of contours, where each contour is represented as a 2D numpy array 
            of (x, y) coordinates.
        desc : list of str, optional
            A list of specific descriptor names to compute. Options include:
            'area', 'aspect_ratio', 'circularity', 'eccentricity', 'extent', 
            'perimeter', 'roundness', 'solidity'. If None, a default set of 
            descriptors is computed.

        Returns:
        -----------
        numpy.ndarray
            2D array of shape (n_contours, n_descriptors) where each row 
            represents the shape descriptors for a contour.
        """
        if desc is None:
            desc = [
                'aspect_ratio', 'circularity', 'eccentricity', 
                'extent', 'roundness', 'solidity', 'area'
            ]

        descriptor_functions = {
            "area": area,
            "aspect_ratio": aspect_ratio,
            "circularity": circularity,
            "eccentricity": eccentricity,
            "extent": extent,
            "perimeter": perimeter,
            "roundness": roundness,
            "solidity": solidity
        }
        descriptors = np.empty((len(contours), len(desc)), dtype=np.float64) if len(contours) else np.array([])
        for i in tqdm(range(len(contours)), desc='Compute simple descriptors', position=0, leave=True):
            contour = contours[i].astype('float32')
            cache = {}
            descriptors[i] = [descriptor_functions[d](contour, _cache=cache) for d in desc]
        
        return descriptors

    # Main methods --------------------------------------------------------------------------------
    
    def preprocess_contours(
        self, 
        n_interp=250, 
        n_smooth=0, 
        scale='perimeter',
        show_progress=True, 
        num_workers=1
    ):
        """
        Preprocesses raw contours by centering, orientation, interpolation and optional smoothing and scaling.
    
        Parameters:
        -----------
        n_interp : int
            Number of points to interpolate each contour to. [Default = 250].
        n_smooth : int
            Number of times to apply smoothing. 0 means no smoothing. [Default = 0]. 
        scale : str or None
            Feature for scale-normalization ('perimeter', 'area', or None for no scaling). [Default = 'perimeter']
        show_progress : bool
            Whether to show a progress bar. [Default = True]
        num_workers : int
            Number of parallel workers. Defaults to 1.
        """
        disable_progress = not show_progress
        
        # Enable tqdm tracking for joblib
        if num_workers > 1:
            # Stream ordered results when supported by the installed joblib.
            options = {'return_as': 'generator'} if 'return_as' in signature(Parallel).parameters else {}
            contours = Parallel(n_jobs=num_workers, backend='loky', **options)(
                delayed(preprocess)(self.raw_contours[i], n_interp, n_smooth, scale) 
                for i in tqdm(range(self.N), desc='Preprocessing contours', disable=disable_progress, position=0, leave=True)
            )
        else:
            
            contours = (preprocess(self.raw_contours[i], n_interp, n_smooth, scale)
                        for i in tqdm(range(self.N), desc='Preprocessing contours', disable=disable_progress, position=0, leave=True))
        
        processed = np.empty((self.N, n_interp, 2), dtype=np.float64) if self.N else np.array([], dtype=np.float64)
        for i, contour in enumerate(contours):
            processed[i] = contour
        self.contours = processed
    
    def get_embedding(
        self, 
        get_descriptor=True,
        desc=None,
        feature_select='variance',
        thrs=None,
        pcs=None,
        keep_intermediate=False,
    ):
        """
        Computes shape embeddings using Fourier Transform and PCA.

        Parameters:
        -----------
        get_descriptor : bool, default=True
            Whether to compute standard shape descriptors on the preprocessed contours.
        desc : list of str, optional
            A list of specific descriptor names to compute if `get_descriptor` is True. 
            Options include: 'area', 'aspect_ratio', 'circularity', 'eccentricity', 
            'extent', 'perimeter', 'roundness', 'solidity'. If None, a default set 
            of descriptors is computed.
        feature_select : {'variance', 'mean'}, default='variance'
            Method to select the most relevant features from the scaled Fourier transform.
            - 'variance' : Retains coefficients with a variance >= `thrs`.
            - 'mean'     : Retains coefficients with a normalized mean >= `thrs`.
        thrs : float, optional
            The numerical threshold utilized by the `feature_select` method. 
            If None, it defaults to 0.01 when using 'variance', and 0.005 when using 'mean'.
        pcs : int, optional
            The maximum number of principal components to retain during PCA. 
            If None, the algorithm determines the number based on differences in explained variance.
            PCA computes at most 100 components.
        keep_intermediate : bool, default=False
            Retain dft and scaled_mft for downstream analysis. If False, both attributes are None.
        """
        
        if self.contours is None:
            raise ValueError("Contours must be preprocessed before embedding computation.")

        if len(self.contours) == 0:
            raise ValueError("At least one preprocessed contour is required.")

        # Create complex contours
        contours = self.contours
        x = contours[:, :, 0]  # Extract x coordinates
        y = contours[:, :, 1]  # Extract y coordinates
        complex_contours = (x + 1j * y)

        # Compute Fourier Transform and scale it
        dft = fft(complex_contours, axis=1, overwrite_x=True)
        del complex_contours
        n_points = np.arange(dft.shape[1])
        A = (2 * np.pi * n_points) / len(n_points)
        # kernel = [1, 1, 0, -1, -1]
        W = 2 * 1j * (np.sin(A) + np.sin(2 * A))
        features = np.sqrt(1 + np.abs(W)**2 + np.abs(W)**4)
        scaled_mft = np.abs(dft)
        if not keep_intermediate:
            dft = None
        if scaled_mft.dtype == np.result_type(features, scaled_mft):
            np.multiply(features, scaled_mft, out=scaled_mft)
        else:
            scaled_mft = features * scaled_mft

        # Feature select
        if feature_select == 'variance':
            temp = np.var(scaled_mft, axis=0)
            if thrs == None:
                thrs = 0.01
            idx = np.where(temp >= thrs)[0]
        elif feature_select == 'mean':
            temp = scaled_mft/np.max(scaled_mft)
            if thrs == None:
                thrs = 0.005
            idx = np.where(np.mean(temp, axis=0) >= thrs)[0]
        else:
            raise ValueError("Error: Only values [variance, mean] are accepted for feature_select.")
        del temp
        if len(idx) == 0:
            raise ValueError("No Fourier features passed the feature-selection threshold.")
        selected_mft = scaled_mft[:,idx]
        if not keep_intermediate:
            scaled_mft = None

        ## Dimension reduction (PCA)
        pca = PCA(n_components=min(100, np.min(selected_mft.shape)))
        pca_data = pca.fit_transform(selected_mft)

        if pcs == None:
            var_rat = pca.explained_variance_ratio_
            var_diff = (var_rat[:(len(var_rat)-1)] - var_rat[1:(len(var_rat))])
            pcs = np.where(var_diff >= 0.001)[0]
            if len(pcs) > 0:
                pcs = pcs[-1] + 2
            else:
                pcs = len(var_rat)
        elif pcs > pca_data.shape[1]:
            print('Number of pcs exceeds the available PCA components')
            print('Changing pcs to ', pca_data.shape[1])
            pcs = pca_data.shape[1]

        del selected_mft, pca
        embedding = pca_data[:,:pcs]
        if embedding.shape[1] != pca_data.shape[1]:
            embedding = embedding.copy(order='K')
        del pca_data
        
        ## Compute Cells descriptors
        descriptors = None
        if get_descriptor:
            if desc is not None:
                descriptors = self.contour_simple_descriptors(contours, desc=desc)
            else:
                descriptors = self.contour_simple_descriptors(contours)

        self.dft = dft
        self.scaled_mft = scaled_mft
        self.selected_features = idx
        self.shape_embedding = embedding
        self.descriptor = descriptors
