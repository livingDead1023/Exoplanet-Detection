1. The Channels Convention (16 → 32 → 64)
It is a massive industry standard in Deep Learning to double the number of filters (channels) as you go deeper into the network.

Why? In the early layers, the AI only needs a few filters to find basic shapes (like a line going up or down). But in the deep layers, the AI needs a huge combination of filters to understand complex patterns. Almost all famous AI models (like VGG, ResNet, and AlexNet) use this exact doubling pattern.
2. The Kernel Size Convention (7 → 5 → 3)
It is also a standard convention to start with a large kernel_size (the "window" the AI looks through) and shrink it later.

Why? At the beginning, a large window (7) helps the AI see the "big picture" of the graph. Deep down in the network, the data has been squashed, so a small window (3) is better for looking at fine, highly-compressed details.
3. The Math calculation (64 * 49)
This number was not a guess at all. It was strictly calculated.

Our input light curve has a length of 3,197.
We used MaxPool1d(kernel_size=4) three times. This function divides the length of the data by 4 at each step.
3,197 ÷ 4 = 799 ÷ 4 = 199 ÷ 4 = 49.
Since the last layer outputs 64 channels, the total data is exactly 64 * 49 = 3136.
4. Trial and Error (Hyperparameter Tuning)
If a judge asks "Could you have used 128 channels instead of 64?", the answer is Yes! In professional AI research, scientists use a process called Hyperparameter Tuning. They write a script that trains the model multiple times using slightly different numbers (maybe 8→16→32, or maybe kernel sizes of 5→3→3). Then, they just look at whichever combination resulted in the highest accuracy and make that their final model. The numbers I gave you are just a very reliable, standard starting point for 1D CNNs!