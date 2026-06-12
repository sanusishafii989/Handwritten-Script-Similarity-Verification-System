import os
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))

from model.siamese_model import SiameseNetwork
from utils.dataset_loader import DatasetLoader
from utils.pair_generator import PairGenerator
from training.trainer import SiameseTrainer

if __name__ == '__main__':
    DATASET_PATH = project_root / 'dataset_quick30'
    TARGET_SIZE = 128
    INPUT_SHAPE = (TARGET_SIZE, TARGET_SIZE, 1)
    EMBEDDING_DIM = 128
    NUM_PAIRS = 400
    EPOCHS = 10
    BATCH_SIZE = 16
    LEARNING_RATE = 0.0001
    TRAIN_SPLIT = 0.8
    VAL_SPLIT = 0.1

    print(f'Using dataset: {DATASET_PATH}')
    dataset_loader = DatasetLoader(DATASET_PATH, target_size=TARGET_SIZE, preprocess=True)
    dataset_loader.print_dataset_info()

    siamese = SiameseNetwork(input_shape=INPUT_SHAPE, embedding_dim=EMBEDDING_DIM)
    model = siamese.build_siamese_model()
    siamese.summary()

    trainer = SiameseTrainer(model, dataset_loader, output_dir=project_root / 'logs', model_dir=project_root / 'saved_models')
    pair_generator = PairGenerator(dataset_loader)

    (train_data, val_data, test_data), batch_size = trainer.prepare_training_data(
        pair_generator,
        num_pairs=NUM_PAIRS,
        batch_size=BATCH_SIZE,
        train_split=TRAIN_SPLIT,
        validation_split=VAL_SPLIT
    )

    history = trainer.train(
        train_data,
        val_data,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE
    )

    test_metrics = trainer.evaluate(test_data, batch_size=BATCH_SIZE)
    model_path = trainer.save_model('quick30_siamese')
    trainer.plot_training_history()
    print('Quick training complete.')
    print('Model saved to', model_path)
