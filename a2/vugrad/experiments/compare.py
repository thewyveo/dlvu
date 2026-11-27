
import _context
import numpy as np
import vugrad as vg
from vugrad.core import Op

EPOCHS = 20
BATCH_SIZE = 128
LR = 0.1
SEED = 42


class ReLU(Op):
    @staticmethod
    def forward(context, x):
        context['x'] = x
        return np.maximum(0, x)

    @staticmethod
    def backward(context, go):
        return go * (context['x'] > 0)


class MLP(vg.Module):
    def __init__(self, input_size, output_size, activation):
        super().__init__()
        self.layer1 = vg.Linear(input_size, 4 * input_size)
        self.layer2 = vg.Linear(4 * input_size, output_size)
        self.activation = activation

    def forward(self, x):
        hidden = self.layer1(x)

        if self.activation == "relu":
            hidden = ReLU.do_forward(hidden)
        else:
            hidden = vg.sigmoid(hidden)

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


def train(activation, xtrain, ytrain, xval, yval, num_classes):
    # Same initial weights for both models
    np.random.seed(SEED)
    model = MLP(xtrain.shape[1], num_classes, activation)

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
        print(f"{activation} | Epoch {epoch+1}: {acc:.2%}")

    return acc


np.random.seed(SEED)
(xtrain, ytrain), (xval, yval), num_classes = vg.load_synth()

results = {}
for activation in ["sigmoid", "relu"]:
    results[activation] = train(
        activation, xtrain, ytrain, xval, yval, num_classes
    )

print("\nFinal validation accuracies:")
for activation, acc in results.items():
    print(f"{activation}: {acc:.2%}")

difference = 100 * (results["relu"] - results["sigmoid"])
print(f"ReLU - Sigmoid: {difference:+.2f} percentage points")
