package dev.bozlak.my_nn_evals;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.factory.Nd4j;

import dev.bozlak.ann.for_notebook_utils.FeatureScaling;

public class SyntheticThreeFeatureBinaryTargetFeatureScaling implements FeatureScaling {

    private INDArray scaleRowMatrix;

    @Override
    public INDArray getScaleVector() {
        return this.scaleRowMatrix;
    }

    @Override
    public void scale(DataSet trainDataset, DataSet testDataset) {
         INDArray scales = Nd4j.onesLike(trainDataset.getFeatures().getRow(0, true));
        scales.putScalar(0, 0, 0.01f);
        scales.putScalar(0, 1, 0.1f);
        scales.putScalar(0, 2, 0.1f);
        this.scaleRowMatrix = scales;

        trainDataset.getFeatures().muliRowVector(scales);
        testDataset.getFeatures().muliRowVector(scales);
    }
}
