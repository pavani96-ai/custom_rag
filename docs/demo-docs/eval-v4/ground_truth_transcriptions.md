# Ground-truth transcriptions (written by hand from the images, for OCR checks)

## dropout_layer_handwritten.pdf (1 page, handwritten lecture notes with diagrams)

Transcription of the handwriting (diagram labels in brackets).

Drop Out Layer
[Diagram: a neural network with inputs x1, x2, x3, x4, an input layer (I/P), hidden layer HL1,
hidden layer HL2 and an output layer (O/P layer). Some neurons are crossed out: x2 and x4 in the
input layer, two of the five neurons in hidden layer 1, two of the neurons in hidden layer 2.]
Input layer: p = 0.5. Hidden layer 1: p = 2/5. Hidden layer 2: p = 0.5.
Generalized Model; Overfitting.
Model -> Training Acc => 90%, Test Acc => 60% (overfitting).
Loss decreases; Optimizers.
Machine Learning: DT (decision tree) => Overfitting => Generalized Model.
Random Forest: Feature Sampling, Row Sampling (many decision trees).
0 <= p <= 1 => hyperparameter
Test data: [Diagram: at test time no neuron is dropped; the weights are multiplied by p:]
w x 0.5 (input layer), w x 2/5 (hidden layer 1), w x 0.5 (hidden layer 2), then O/P.
p = 0.5, p = 2/5, p = 0.5.

## activation_functions_handwritten.pdf (7 pages, handwritten lecture notes with graphs)

Transcription of the handwriting (graph and diagram content in brackets).

Page 1. Activation Functions
1. Sigmoid Activation function [0 to 1]
z = sum over i = 1 to n of W^T x + b
sigma(x) = 1 / (1 + e^-x); sigma(z) => 0 to 1
[Graphs of sigma(x) and its derivative; the derivative peaks at 0.25.]
d sigma(z) / dz = 0 to 0.25
[Diagram: x1 -> neurons with weights w1, w2, w3, biases b1, b2, b3, outputs O1, O2, O3 -> O/P,
Loss decreases. Forward Propagation left to right, Backward Propagation right to left.]
Weight update: w2new = w2old - eta * dL/dw2old, with learning rate 0.001.
dL/dw2old = dL/dO3 * dO3/dO2 * dO2/dw2 (example values 0.20 * 0.01 ...); the gradient becomes
0.00001 => w2new is approximately w2old.
Let z = (O2 * w3) + b3.
dO3/dO2 = d(sigma(z))/dz * dz/dO2 = [0 - 0.25] * d[(O2 * w3) + b3]/dO2 = [0 - 0.25] * w3
=> small value.

Page 2. Advantages (sigmoid)
1. Binary classification suitable.
2. Clear prediction i.e. very close to 1 or 0.
Disadvantages (sigmoid)
1. Prone to vanishing gradient problem.
2. Function output is not zero centred => efficient weight updation (needs zero centred).
3. Mathematical operation are relatively time consuming.
Zero centered <= standardization => efficient weight updation.
2. Tanh Activation Function
Forward propagation: tanh x = (e^x - e^-x) / (e^x + e^-x) => -1 to 1
Backward: derivative 0 to 1 (Sigmoid derivative: 0 to 0.25).
[Same forward and backward propagation diagram.]

Page 3.
dO3/dO2 = d(tanh(z))/dz * dz/dO2 = [0 - 1] * w3 => small value.
Advantages (tanh)
1. Zero centric => weight updation is efficient.
Disadvantages (tanh)
1. Prone to vanishing gradient problem.
2. Time complexity.
Tanh => 0 to 1, Sigmoid => 0 to 0.25 (derivative ranges)
3. Relu Activation Function [Rectified Linear Unit]
ReLU = max(0, x)
[Graphs: ReLU(x) and its derivative dReLU(x)/dx, which is 0 or 1.]
[Diagram: a neuron whose derivative is 0 is crossed out and labelled Dead Neuron.]

Page 4.
dO3/dO2 = d(relu(z))/dz * dz/dO2 = [0 or 1] * w3 (0 for -ve, 1 for +ve)
If derivative of Relu output is 1 => weight updation will happen.
If Relu output is 0 => Dead Neuron.
w2new = w2old - eta * dL/dw2old, where dL/dw2old => 0.
If derivative of Relu(z) is 0: w2new is approximately w2old => Dead Neuron.
If z = +ve, d Relu(z)/dz = 1.
If z = -ve, d Relu(z)/dz = 0.

Page 5. Advantages (ReLU)
1. Solving vanishing gradient problem.
2. Max(0, x) -> calculation is superfast. The Relu function has a linear relationship.
3. It is much faster than Sigmoid or Tanh.
Disadvantages (ReLU)
1. Dead Neuron.
2. Relu function o/p (0, x) => 0 or +ve number => It is not zero centric.
4. Leaky Relu And Parametric Relu
max(alpha x, x), alpha is a hyperparameter; alpha = 0.01, 0.02, 0.03
f(x) = max(0.01x, x)
[Graphs: forward f(x) and backward df(x)/dx.]
Relu -> Dead Neuron -> Dead Relu Problem
Advantages (Leaky ReLU)
1. Leaky Relu has all the advantage of Relu.
2. It removes the Dead Relu Problem.
Disadvantage (Leaky ReLU)
1. It is not zero centric.

Page 6. 5. ELU (Exponential Linear Units)
f(x) = x if x > 0; alpha (e^x - 1) otherwise.
[Graphs: forward propagation f(x) and backward propagation df(x)/dx.]
It is used to solve Relu problems.
Advantages (ELU)
1. No Dead Relu Issues.
2. Zero centered.
Disadvantage (ELU)
1. Slightly more computationally intensive.
6. Softmax Activation function [Multiclass Classification Problem]
[Diagram 1: Binary Classification; the O/P layer uses Sigmoid Activation, 0 to 1;
>= 0.5 => 1, < 0.5 => 0.]
[Diagram 2: O/P layer -> Softmax with four outputs: Cat -1, Dog 0, Monkey 3, Horse 5.]
Softmax Activation: Softmax = e^(y_i) / sum over k of e^(y_k), with y_i = O * w + b.

Page 7.
Softmax => Cat = e^-1 / e^(-1+0+3+5) = 0.00033
Dog = e^0 / e^(-1+0+3+5) = 0.0024
Monkey = e^3 / e^(-1+0+3+5) = 0.0183
Horse = e^5 / e^(-1+0+3+5) = 0.1353
Pr(Horse) = 0.1353 / (0.00033 + 0.0024 + 0.0183 + 0.1353) is approximately 86%
7. Which Activation Function To Use When?
Hidden Layers -> Sigmoid or Tanh => Vanishing Gradient Problem.
Hidden layers: Relu or its variant Prelu, Leaky Relu, Elu.
O/P layer: Softmax => Multiclass Classification.
Sigmoid -> Binary Classification.

## einstein_szilard_1939_scan.pdf (2 pages, typed, scanned, public domain)

Full text of both pages (checked word by word against the readable parts of the app's OCR).

Albert Einstein
Old Grove Rd.
Nassau Point
Peconic, Long Island
August 2nd, 1939

F.D. Roosevelt,
President of the United States,
White House
Washington, D.C.

Sir:

Some recent work by E.Fermi and L. Szilard, which has been communicated to me in manuscript,
leads me to expect that the element uranium may be turned into a new and important source of
energy in the immediate future. Certain aspects of the situation which has arisen seem to call
for watchfulness and, if necessary, quick action on the part of the Administration. I believe
therefore that it is my duty to bring to your attention the following facts and
recommendations:

In the course of the last four months it has been made probable - through the work of Joliot in
France as well as Fermi and Szilard in America - that it may become possible to set up a
nuclear chain reaction in a large mass of uranium, by which vast amounts of power and large
quantities of new radium-like elements would be generated. Now it appears almost certain that
this could be achieved in the immediate future.

This new phenomenon would also lead to the construction of bombs, and it is conceivable -
though much less certain - that extremely powerful bombs of a new type may thus be constructed.
A single bomb of this type, carried by boat and exploded in a port, might very well destroy the
whole port together with some of the surrounding territory. However, such bombs might very well
prove to be too heavy for transportation by air.

The United States has only very poor ores of uranium in moderate quantities. There is some good
ore in Canada and the former Czechoslovakia, while the most important source of uranium is
Belgian Congo.

In view of this situation you may think it desirable to have some permanent contact maintained
between the Administration and the group of physicists working on chain reactions in America.
One possible way of achieving this might be for you to entrust with this task a person who has
your confidence and who could perhaps serve in an inofficial capacity. His task might comprise
the following:

a) to approach Government Departments, keep them informed of the further development, and put
forward recommendations for Government action, giving particular attention to the problem of
securing a supply of uranium ore for the United States;

b) to speed up the experimental work, which is at present being carried on within the limits of
the budgets of University laboratories, by providing funds, if such funds be required, through
his contacts with private persons who are willing to make contributions for this cause, and
perhaps also by obtaining the co-operation of industrial laboratories which have the necessary
equipment.

I understand that Germany has actually stopped the sale of uranium from the Czechoslovakian
mines which she has taken over. That she should have taken such early action might perhaps be
understood on the ground that the son of the German Under-Secretary of State, von Weizsäcker,
is attached to the Kaiser-Wilhelm-Institut in Berlin where some of the American work on uranium
is now being repeated.

Yours very truly,
Albert Einstein

Archive marks: a64a01, a64a02.
