package dev.bozlak.my_nn_evals;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.factory.Nd4j;

import dev.bozlak.my_nn_evals.non_planar_regression.FeatureAndLabelScaling;

public class SyntheticTwoFeaturesNonPlanarRegressionScaling implements FeatureAndLabelScaling {
    
    private INDArray scaleRowMatrix;
    private float scaleForLabels;

    @Override
    public INDArray getScaleVector() {
        return this.scaleRowMatrix;
    }

    @Override
    public void scale(DataSet trainDataset, DataSet testDataset) {
         INDArray scales = Nd4j.onesLike(trainDataset.getFeatures().getRow(0, true));
        scales.putScalar(0, 0, 0.1f);
        scales.putScalar(0, 1, 0.1f);
        this.scaleRowMatrix = scales;

        trainDataset.getFeatures().muliRowVector(scales);
        testDataset.getFeatures().muliRowVector(scales);
    }

    @Override
    public float getLabelScale() {
        return this.scaleForLabels;
    }

    @Override
    public void scaleLabels(INDArray trainDatasetLabelMatrix, INDArray testDatasetLabelMatrix) {
        float scaleValue = 0.01f;
        this.scaleForLabels = scaleValue;

        trainDatasetLabelMatrix.muli(scaleValue);
        testDatasetLabelMatrix.muli(scaleValue);
    }
}
