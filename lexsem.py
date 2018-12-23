#!/usr/bin/env python
# -*- coding: utf8 -*-

'''
Baseline for detecing lexical semantic relations in context
The starting script for the assignment 4 for the ComSem course
Contact: L.Abzianidze{at}rug.nl for details
'''
# usage:
# run unsupervised baseline on the train and validation datasets
# python3 lexsem.py --base mfs --train train.tsv  --valid validation.tsv
# run machine learning model
# python3 lexsem.py --ml ml --train train.tsv
# get statistics about datasets
# python3 lexsem.py --stats  train.tsv

from __future__ import unicode_literals
import os
import sys
import codecs
import argparse
import re
import numpy as np
import pandas as pd
from collections import Counter

from nltk.corpus import wordnet as wn
from nltk.wsd import lesk
import nltk
from pywsd.lesk import *

from sklearn.naive_bayes import *
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer



#################################
def parse_arguments():
    '''Read arguments from a command line'''
    parser = argparse.ArgumentParser(description='lexical semantic relations in context')
    parser.add_argument(
        '--train', default='', metavar='PATH',
        help='File containing training data')
    parser.add_argument(
        '--valid', default='', metavar='PATH',
        help='File containing validation data')
    parser.add_argument(
        '--test', default='', metavar='PATH',
        help='File containing test data')
    parser.add_argument(
        '--stats', default='', metavar='PATH',
        help='Print only data stats')
    parser.add_argument(
        '--base', default='', choices=['mfs', 'maj', 'f', 's', 'a'], metavar='[mfs, maj, f, s, a]',
        help='Baseline classifier')
    parser.add_argument(
        '--ml', default = '', choices=['ml'], metavar = '[ml]',
        help='machine learning')
    parser.add_argument(
        '-v', '--verbose', dest='v', default=0, type=int, metavar='N',
        help='verbosity level of reporting')
    args = parser.parse_args()
    return args


#################################
class Pair:
    '''Class of a labeled pair of words in context
       with the following instance variables:
       .index - the index of the pair in the dataset
       .lw    - left word
       .rw    - right word
       .ls    - left sentence
       .rs    - right sentence
       .rsw  - left sentence's left context
       .lsw   - left sentence's word
       .lsw  - left sentence's right context
       .rslc  - right sentence's left context
       .rsw   - right sentence's word
       .rsrc  - right sentence's right context
       .rel   - semantic relation
       .cnf   - confidence
    '''

    def __init__(self, index, problem):
        "Initialization from tab separated parts"
        self.index = index
        # read components of the raw problem
        parts = problem.strip().split('\t')
        assert len(parts) == 6, "The problem {} is ill-formed".format(self.index)
        # define instance variables
        (self.lw, self.rw) = parts[0:2]
        left_triple = senx2triple(parts[2], 'x')
        right_triple = senx2triple(parts[3], 'y')
        (self.rsw, self.lsw, self.lsw) = left_triple
        (self.rslc, self.rsw, self.rsrc) = right_triple
        self.ls = ' '.join(left_triple)
        self.rs = ' '.join(right_triple)
        self.rel = parts[4]
        self.cnf = parts[5]


#################################
def senx2triple(sen, tag):
    '''Convert a sentence with <tag>word</tag> in a triple of
       a left context, a word, and a right context
    '''
    regex = '(.*)<{0}>(.+)</{0}>(.*)'.format(tag)
    m = re.match(regex, sen.strip())
    if not m:
        raise RuntimeError('{} is not <{}>-formatted properly'.format(sen, tag).encode('utf-8'))
    return (m.group(1).strip(), m.group(2).strip(), m.group(3).strip())


#################################
def dataset_stats(pairs):
    '''Get the stats of the dataset'''
    total = len(pairs)
    print("Number of pairs: {}".format(total))
    # relation class distribution
    print("Relation labels:")
    for (rel, frq) in Counter([p.rel for p in pairs]).most_common():
        print("  {:>20}   {:>5}   {:>.1f}%".format(rel, frq, float(frq) * 100 / total))
    # top 10 most frequent words
    print("10 most frequent words:")
    words = [p.lw for p in pairs] + [p.rw for p in pairs]
    for (w, frq) in Counter(words).most_common(10):
        print("  {:>20}   {:>5}   {:>.1f}%".format(w, frq, float(frq) * 100 / (2 * total)))
    return True


##################################
def file2pairs_labs(filepath):
    '''read problems as Pair objects from the file'''
    with codecs.open(filepath, 'r', 'utf-8') as f:
        pairs = [Pair(i, line) for (i, line) in enumerate(f, start=1)]
        labels = [p.rel for p in pairs]
    return (pairs, labels)


##################################
def majority_baseline(p):
    '''Majority baseline.
       The baseline assigns the most frequent semantic relation to all pairs
    '''
    return 'independent'


##################################
def mfs_baseline(p):
    '''Most frequent sense baseline.
       The baseline assigns the most frequent sense to each word in a pair
       and based on wordnet finds out thee semantic relation between those senses
    '''    
    l_synsets = wn.synsets(p.lw)
    r_synsets = wn.synsets(p.rw)
    # if not possible to find a MFS than output most frequent class
    if not (l_synsets or r_synsets):
        return 'independent'
    # assign the first synset sense (as it is the most frequent)
    l_ss = l_synsets[0]
    r_ss = r_synsets[0]
    if l_ss == r_ss:
        return 'equivalence' 
    # check hypernyms and hyponyms 
    #FIXME (only one step) no recursion
    if r_ss in l_ss.hypernyms():
        return 'forward_entailment'
    if l_ss in r_ss.hypernyms():
        return 'reverse_entailment' 
    # they are siblings
    if set(l_ss.lowest_common_hypernyms(r_ss)) & set(l_ss.hypernyms()):
        return 'alternation'
    # other way related
    # FIXME only holonyms used
    if l_ss in r_ss.member_holonyms() or r_ss in l_ss.member_holonyms():
        return 'other-related'
    # fall-back on the most frequent relation
    return 'independent' 
    
    
##################################
def aria(p):
    '''Most frequent sense baseline.
       The baseline assigns the most frequent sense to each word in a pair
       and based on wordnet finds out thee semantic relation between those senses
    '''    
    counter = 0
    l_synsets = wn.synsets(p.lw)
    r_synsets = wn.synsets(p.rw)
    # if not possible to find a MFS than output most frequent class
    if not (l_synsets or r_synsets):
        return 'independent'
    # assign the first synset sense (as it is the most frequent)
    l_ss = l_synsets[0]
    r_ss = r_synsets[0]
    if l_ss in r_synsets:
        return 'equivalence' 
    # check hypernyms and hyponyms 
    #FIXME (only one step) no recursion
    for i in range(len(l_ss.hypernym_paths())):
        if r_ss in l_ss.hypernym_paths()[i]:
            return 'forward_entailment'
    for i in range(len(r_ss.hypernym_paths())):
        if l_ss in r_ss.hypernym_paths()[i]:
            return 'reverse_entailment'
    # they are siblings
    if set(l_ss.lowest_common_hypernyms(r_ss)) & set(l_ss.hypernyms()):
        # print set(l_ss.lowest_common_hypernyms(r_ss)) , set(l_ss.hypernyms())
        return 'alternation'
    if set(r_ss.lowest_common_hypernyms(l_ss)) & set(r_ss.hypernyms()):
        # print set(l_ss.lowest_common_hypernyms(r_ss)) , set(l_ss.hypernyms())
        return 'alternation'
    # other way related
    for i in range(len(l_synsets)):
        for j in range(len(r_synsets)):
            if l_synsets[i] in r_synsets[j].member_holonyms() or r_synsets[j] in l_synsets[i].member_holonyms():
                return 'other-related'
    for i in range(len(l_synsets)):
        for j in range(len(r_synsets)):
            if l_synsets[i] in r_synsets[j].part_meronyms() or r_synsets[j] in l_synsets[i].part_meronyms():
                return 'other-related'
    for i in range(len(l_synsets)):
        for j in range(len(r_synsets)):
            if l_synsets[i] in r_synsets[j].substance_meronyms() or r_synsets[j] in l_synsets[i].substance_meronyms():
                return 'other-related'
    for i in range(len(l_synsets)):
        for j in range(len(r_synsets)):
            if l_synsets[i] in r_synsets[j].entailments() or r_synsets[j] in l_synsets[i].entailments():
                return 'other-related'    
 
    return 'independent' 


##################################
def frida(p):
    '''This classification function uses lesk to find a synset
       and assigns the most frequent sense to each word in a pair
       and based on wordnet finds out the semantic relation between those senses
    '''
    # find most probable synset according to lesk algorithm
    
    # nltk
#    l_ss = lesk(p.ls, p.lw, "n")
#    r_ss = lesk(p.rs, p.rw, "n")
    
    # pywsd
    l_ss = cosine_lesk(p.ls, p.lw)
    r_ss = cosine_lesk(p.rs, p.rw)
    
    label = ""
    
    # if not possible to find a MFS than output most frequent class
    if not (l_ss or r_ss):
        label = 'independent'
    if l_ss == r_ss:
        label = 'equivalence'
    # check hypernyms and hyponyms
    # FIXME (only one step) no recursion
    elif r_ss in l_ss.hypernyms():
        label = 'forward_entailment'
    elif l_ss in r_ss.hypernyms():
        label = 'reverse_entailment'
    # they are siblings or antonyms
    elif set(l_ss.lowest_common_hypernyms(r_ss)) & set(l_ss.hypernyms()) or l_ss in r_ss.lemmas()[0].antonyms():
        label = 'alternation'
    # other way related
    # holonyms and meronyms
    elif l_ss in r_ss.member_holonyms() or r_ss in l_ss.member_holonyms() \
    or l_ss in r_ss.part_meronyms() or r_ss in l_ss.part_meronyms() \
    or l_ss in r_ss.substance_meronyms() or r_ss in l_ss.substance_meronyms():
        label = 'other-related'
    # fall-back on the most frequent relation
    elif label == "":
        label = 'independent'
#    print(p.lw, '\t\t', l_ss, "\t", p.rel, label)
#    print(p.rw, '\t\t', r_ss, "\t", p.rel, label)
    return label


##################################
def stepan(p):
    '''Simple Lesk from nltk for which I used Pos tags extracted by nltk.
    To be readable for Lesk, this pos tags are converted to the 'n', 'v', 'j' format.
    Also the recursion for forward/reverse entailment is added.
    '''
    l_synsets = wn.synsets(p.lw)
    r_synsets = wn.synsets(p.rw)
    # if not possible to find a MFS than output most frequent class
    if not (l_synsets or r_synsets):
        label = 'independent'
    # assign synsets based on simple Lesk algorithm
    l_ss = find_synset(p.ls, p.lw, p.lsw)
    r_ss = find_synset(p.rs, p.rw, p.rsw)
    forward = forward_ent(l_ss, r_ss)
    reverse = forward_ent(r_ss, l_ss)
    if l_ss == r_ss:
        label = 'equivalence'
        # check hypernyms and hyponyms
    elif forward== True:
        label = 'forward_entailment'
    elif reverse== True:
        label = 'reverse_entailment'
    elif set(l_ss.lowest_common_hypernyms(r_ss)) & set(l_ss.hypernyms()):
        label = 'alternation'
    # other way related
    # FIXME only holonyms used
    elif l_ss in r_ss.member_holonyms() or r_ss in l_ss.member_holonyms():
        label = 'other-related'
    # fall-back on the most frequent relation
    else:
        label = 'independent'
    return label


##################################
def find_synset(sentence, w, sw):
    try:
        tokens = nltk.word_tokenize(sentence)
        tag = nltk.pos_tag(tokens)[tokens.index(sw)][1]
        if tag[0].lower() == 'n':
            tag = 'n'
        elif tag[0].lower() == 'v':
            tag = 'v'
        elif tag[0].lower() == 'j':
            tag = 'a'
    except:
        tag = 'n'
    synset = cosine_lesk(sentence, w) # cosine_lesk performs better than nltk's lesk
    #synset = lesk(sentence, w, pos=tag)
    if synset is None:
        synset = lesk(sentence, w)
    return synset


##################################
def forward_ent(l_ss, r_ss):
    hyper = lambda s: s.hypernyms()
    first_level = list(l_ss.closure(hyper))
    forward_entailment = r_ss in first_level
    for i in range(len(first_level)):
        #     print(l_synsets[0],"\n", list(l_synsets[0].closure(hyper)),"\n\n",
        #           r_synsets[i], "\n",list(r_synsets[i].closure(hyper)))
        second_level = list(first_level[i].closure(hyper))
        if r_ss in second_level:
            forward_entailment = True
        for j in range(len(second_level)):
            third_level = list(second_level[j].closure(hyper))
            if r_ss in third_level:
                forward_entailment = True
            for v in range(len(third_level)):
                fourth_level = list(third_level[v].closure(hyper))
                if r_ss in fourth_level:
                    forward_entailment = True
    return forward_entailment
    

##################################
def features(X):
    ''' returns an np array with features for machine learning'''
    labels = []
    similarities= []
    equivalence = []
    l_hypernyms = []
    r_hypernyms = []
    siblings = []
    holonyms = []
    meronyms = []
    confidence = []
    l_bow = []
    r_bow = []
    lsw, rsw = [], []

    for pair in X:

        l_ss = wn.synsets(pair.lw)[0]
        r_ss = wn.synsets(pair.rw)[0]
        #l_ss = find_synset(pair.ls, pair.lw, pair.lsw)
        #r_ss = find_synset(pair.rs, pair.rw, pair.rsw)
        # bag of words of context sentence
        l_bow.append(pair.ls)
        r_bow.append(pair.rs)
        # left word and right word in context sentence
        lsw.append(pair.lsw)
        rsw.append(pair.rsw)
        # label according to aria's classification
        labels.append(aria(pair))
        # confidence of relation
        confidence.append(pair.cnf)
        if l_ss == r_ss:
            equivalence.append(1)
        else:
            equivalence.append(0)
        # hypernyms and hyponyms 
        if r_ss in l_ss.hypernyms():
            l_hypernyms.append(1)
        else:
            l_hypernyms.append(0)
        if l_ss in r_ss.hypernyms():
            r_hypernyms.append(1)
        else:
            r_hypernyms.append(0)
        # siblings
        if set(l_ss.lowest_common_hypernyms(r_ss)) & set(l_ss.hypernyms()):
            siblings.append(1)
        else:
            siblings.append(0)
        # holonyms
        if l_ss in r_ss.member_holonyms() or r_ss in l_ss.member_holonyms():
            holonyms.append(1)
        else:
            holonyms.append(0)
        # meronyms
        if l_ss in r_ss.substance_meronyms() or r_ss in l_ss.substance_meronyms() \
        or l_ss in r_ss.part_meronyms() or r_ss in l_ss.part_meronyms():
            meronyms.append(1)
        else:
            meronyms.append(0)
        # similarities (between 0 and 1, assign 0.5 if no similarity available)
        similarity = l_ss.path_similarity(r_ss)
        if similarity == None:
            similarity = 0.5
        similarities.append(similarity)

    # bag of words
#    l_bow = TfidfVectorizer().fit_transform(l_bow)
#    r_bow = TfidfVectorizer().fit_transform(r_bow)
#    l_bow = pd.DataFrame(l_bow.toarray())
#    r_bow = pd.DataFrame(r_bow.toarray())
#    bow_features = pd.DataFrame(l_bow)

    # change categorical variable to numbers
    labels = LabelEncoder().fit_transform(labels)
    rsw = LabelEncoder().fit_transform(rsw)
    lsw = LabelEncoder().fit_transform(lsw)

    features = pd.DataFrame(data={'labels': labels, 
                                  'confidence': confidence, 
                                  'equivalence': equivalence,
                                  'l_hypernyms': l_hypernyms, 
                                  'r_hypernyms': r_hypernyms, 
                                  'siblings': siblings, 
                                  'holonyms': holonyms, 
                                  'meronyms': meronyms, 
                                  'similarity': similarities, 
                                  'rsw': rsw, 
                                  'lsw': lsw, 
                                  })

#    features = pd.concat([l_bow, r_bow, features])

    print(features)
    X = np.array(features)
#    X2 = np.array(bow_features)
    return X


##################################
def draw_matrix(matrix, labels):
    '''draw confusion matrix (gold, pred)'''
    print('-' * 70)
    print('{:>20} '.format('GOLD\\PRED'))
    for i in labels:
        print('{:>20} '.format(i))
        for j in labels:
            print(matrix[(i, j)], end = '  ')
        print('')
    print('-' * 70)


##################################
def f_score(matrix, label):
    '''Calculate the F-scores for a particular label'''
    (prec, rec) = (0, 0)
    system_positives = sum([count for ((gold, pred), count) in matrix.items() if pred == label])
    true_positives = matrix[(label, label)]
    all_positives = sum([count for ((gold, pred), count) in matrix.items() if gold == label])
    f_score = 2 * float(true_positives) / (system_positives + all_positives)
    precision = float(true_positives) / system_positives if system_positives else 0
    recall = float(true_positives) / all_positives
    return {'f': f_score, 'p': precision, 'r': recall}


##################################
def evaluate(pred, gold, title=''):
    '''Compare predictions to gold standard'''
    if len(pred) != len(gold):
        raise RuntimeError('Predictions and gold length do not match')
    labels = sorted(set(pred + gold))
    # get confusion matrix and correct guesses
    matrix = Counter()
    correct = 0
    for (i, p) in enumerate(pred):
        matrix.update([(gold[i], p)])
        correct += (p == gold[i])
    # get mean F-score, precision and recall
    f_mean = 100 * sum([f_score(matrix, lab)['f'] for lab in labels]) / float(len(labels))
    p_mean = 100 * sum([f_score(matrix, lab)['p'] for lab in labels]) / float(len(labels))
    r_mean = 100 * sum([f_score(matrix, lab)['r'] for lab in labels]) / float(len(labels))
    # print matrix and accuracy
    print('{:*^70}'.format(title))
    draw_matrix(matrix, labels)
    accuracy = float(correct) * 100 / len(pred)
    print('Accuracy = {:.1f}%'.format(accuracy))
    print('P_mean = {:.1f}%'.format(p_mean))
    print('R_mean = {:.1f}%'.format(r_mean))
    print('F_mean = {:.1f}%'.format(f_mean))
    print('*' * 70)
    return {'correct': correct, 'fmean': f_mean, 'pmean': p_mean, 'rmean': r_mean, 'matrix': matrix,
            'accuracy': accuracy}


############# MAIN ###############
if __name__ == '__main__':
    args = parse_arguments()
    # print data statistics and exit
    if args.stats:
        dataset_stats(file2pairs_labs(args.stats)[0])
        sys.exit()

    # baseline + our systems
    systems = {'s': 'stepan', 'f': 'frida', 'a': 'aria', 'mfs': 'mfs_baseline', 'maj': 'majority_baseline'}
    if args.base:
        baseline = globals()[systems[args.base]]
        if args.train:
            (train_pairs, gold_train) = file2pairs_labs(args.train)
            pred_train = [baseline(pair) for pair in train_pairs]
            evaluate(pred_train, gold_train, title=' TRAIN ')
        if args.valid:
            (valid_pairs, gold_valid) = file2pairs_labs(args.valid)
            pred_valid = [baseline(pair) for pair in valid_pairs]
            evaluate(pred_valid, gold_valid, title=' VALID ')
        if args.test:
            (test_pairs, gold_test) = file2pairs_labs(args.test)
            pred_test = [baseline(pair) for pair in test_pairs]
            evaluate(pred_test, gold_test, title=' TEST ')

    # machine learning
    if args.ml:
    
        # training
        (train_pairs, gold_train) = file2pairs_labs(args.train)
        Ytrain = [label for label in gold_train]
        pairs = [pair for pair in train_pairs]
        Xtrain = features(pairs)
        clf = MultinomialNB()
        clf.fit(Xtrain, Ytrain)
        pred_train = clf.predict(Xtrain)
        evaluate(list(pred_train), gold_train, title=' TRAIN ')


        # validation + testing
        if args.valid:
            (valid_pairs, gold_valid) = file2pairs_labs(args.valid)
            pairs = [pair for pair in valid_pairs]
            Xvalid = features(pairs)
            pred_valid = clf.predict(Xvalid)
            evaluate(list(pred_valid), gold_valid, title=' VALID ')
        if args.test:
            (test_pairs, gold_test) = file2pairs_labs(args.test)
            pairs = [pair for pair in test_pairs]
            Xtest = features(pairs)
            pred_test = clf.predict(Xtest)
            evaluate(list(pred_test), gold_test, title=' TEST ')

    # command for train only: python3 lexsem.py --ml ml --train train.tsv
    # command for train+valid+test: python3 lexsem.py --ml ml --train train.tsv --valid validation.tsv --test test.tsv
