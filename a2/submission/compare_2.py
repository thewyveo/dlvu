
import _context
import numpy as np
import vugrad as vg

EPOCHS = 5
BATCH_SIZE = 128
LR = 0.1
SEED = 42


class MLP(vg.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.layer1 = vg.Linear(input_size, 8 * input_size)
        self.layer2 = vg.Linear(8 * input_size, output_size)

    def forward(self, x):
        hidden = vg.sigmoid(self.layer1(x))
        output = self.layer2(hidden)
        return vg.logsoftmax(output)

    def parameters(self):
        return self.layer1.parameters() + self.layer2.parameters()


def validation_accuracy(model, xval, yval):
    output = model(vg.TensorNode(xval))
    predictions = np.argmax(output.value, axis=1)
    accuracy = np.mean(predictions == yval)
    output.clear()
    return accuracy


def train(xtrain, ytrain, xval, yval, num_classes):
    np.random.seed(SEED)
    model = MLP(xtrain.shape[1], num_classes)

    for epoch in range(EPOCHS):
        for start in range(0, len(xtrain), BATCH_SIZE):
            end = start + BATCH_SIZE

            batch = vg.TensorNode(xtrain[start:end])
            targets = ytrain[start:end]

            output = model(batch)
            loss = vg.logceloss(output, targets)
            loss.backward()

            for param in model.parameters():
                param.value -= LR * param.grad

            loss.zero_grad()
            loss.clear()

        acc = validation_accuracy(model, xval, yval)
        print(f"Epoch {epoch+1}: {acc:.2%}")

    return acc


np.random.seed(SEED)
(xtrain, ytrain), (xval, yval), num_classes = vg.load_synth()

accuracy = train(xtrain, ytrain, xval, yval, num_classes)
print(f"\nFinal validation accuracy: {accuracy:.2%}")
