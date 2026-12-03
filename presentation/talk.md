# Five-minute poster presentation

Follows the three-column poster, left to right. About 560 spoken words, which is roughly 4 min 40 s at 120 words per minute and leaves time to point at the figures. Swap speakers freely. Bracketed cues are silent.

## 0:00–1:30 · Zifeng Zhou · Background & motivation

[Point to the truck.]

This truck has moved one pixel to the right. It's still the same truck, but the bright pixels on the right show that almost every edge changed. Inside a network, pooling keeps only the strongest response in each small window. When an edge crosses a window boundary, a different response wins, and the classifier can change its answer.

We saw this in an earlier assignment, where one-pixel moves changed about twenty percent of predictions. That model had been selected on test data, so we used it only as a pilot and trained everything fresh for this project.

Zhang proposed blur pooling, which smooths the feature map before shrinking it. Later methods improved on this, but they were mostly tested on circular shifts and large networks. Our question is narrower and practical: if a small classifier has already been trained on shifted images, does blur still add stability, and does it cost accuracy?

## 1:30–3:00 · Hongbo Yu · Experiment & model

[Point to the bar diagram, then the table.]

This toy example shows the mechanism. One strong response moves by one position. Standard max pooling moves the whole response into the next output cell. Blur pooling splits the response between neighbours, so the output changes half as much.

We used standard colour CIFAR-10 and a small LeNet with the same 83,126 parameters in every version. Only the two pooling layers differ. The table crosses two choices: standard or blur pooling, and training with or without random shifts of up to two pixels. We trained three seeds of each. Within a seed, all four models start from identical weights and see images in the same order, and the two augmented models get identical shifts. Checkpoints were chosen on clean validation data only.

At test time we move each image one, two or four pixels in four directions. The flip rate is the share of moved views whose predicted class changes. Before testing, we required fewer flips in every seed and no more than a one-point accuracy loss.

## 3:00–4:40 · Haotian Si · Results & conclusion

[Point to the 1-pixel cluster, then across to 4 pixels.]

Even after shift training, blur cut one-pixel flips from 15.7 to 10.0 percent. That's 5.6 points, about a third of the remaining flips, and it held in all three seeds and with both ways of filling the border. At two pixels the gain halves, and at four pixels it disappears. Four pixels is the network's total stride, and that shift also crops real image content.

[Point to the accuracy chart.]

Mean accuracy changed little. Clean and shifted accuracy changed by plus 0.04 and plus 0.11 points on average, well inside the allowed one-point loss, although seed zero lost 0.7 points of clean accuracy. The same pattern held on the 9,000 test images our pilot never saw.

With standard pooling, shift training brought one-pixel flips down from 28.2 to 15.7 percent. Adding blur brought them down again to 10.0 percent. For this classifier, that extra stability matters most for small shifts. A question for future work is whether its internal features also change less. Thank you.
