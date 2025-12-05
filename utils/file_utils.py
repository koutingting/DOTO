# File utilities for KTT project
# These functions are extracted from xinshuo_io for better organization

import os
import sys
import time
import glob
import glob2
import numpy as np

# Safe path function (simplified version)
def safe_path(input_path, warning=True, debug=True):
    """
    Ensure path is valid and normalized
    """
    if not isinstance(input_path, str):
        if debug:
            raise TypeError('input path is not a string')
        return ''
    return os.path.normpath(input_path)

# Check if path exists
def is_path_exists(input_path):
    """
    Check if a path exists
    """
    return os.path.exists(safe_path(input_path))

# Check if path is a folder
def isfolder(input_path):
    """
    Check if a path is a folder
    """
    return os.path.isdir(safe_path(input_path))

# Check if path is a file
def isfile(input_path):
    """
    Check if a path is a file
    """
    return os.path.isfile(safe_path(input_path))

# Check if input is logical (boolean)
def islogical(input_var):
    """
    Check if input is a boolean
    """
    return isinstance(input_var, bool)

# Check if input is integer
def isinteger(input_var):
    """
    Check if input is an integer
    """
    return isinstance(input_var, int)

# Check if input is a list
def islist(input_var):
    """
    Check if input is a list
    """
    return isinstance(input_var, list)

# Check if input is a string
def isstring(input_var):
    """
    Check if input is a string
    """
    return isinstance(input_var, str)

def fileparts(input_path, warning=True, debug=True):
    """
    Return a tuple containing (directory, filename, extension)
    """
    good_path = safe_path(input_path, debug=debug)
    if len(good_path) == 0: 
        return ('', '', '')
    if good_path[-1] == '/':
        if len(good_path) > 1: 
            return (good_path[:-1], '', '')  # ignore the final '/'
        else: 
            return (good_path, '', '')  # ignore the final '/'
    
    directory = os.path.dirname(os.path.abspath(good_path))
    filename = os.path.splitext(os.path.basename(good_path))[0]
    ext = os.path.splitext(good_path)[1]
    return (directory, filename, ext)

def mkdir_if_missing(input_path, warning=True, debug=True):
    """
    Create a directory if it doesn't exist
    """
    good_path = safe_path(input_path, warning=warning, debug=debug)
    dirname, _, _ = fileparts(good_path)
    if not is_path_exists(dirname): 
        mkdir_if_missing(dirname)
    if isfolder(good_path) and not is_path_exists(good_path): 
        os.mkdir(good_path)

def load_list_from_folder(folder_path, ext_filter=None, depth=1, recursive=False, sort=True, save_path=None, debug=True):
    """
    Load a list of files or folders from a system path
    """
    folder_path = safe_path(folder_path)
    if debug: 
        assert isfolder(folder_path), 'input folder path is not correct: %s' % folder_path
    if not is_path_exists(folder_path): 
        print('the input folder does not exist %s\n' % folder_path)
        return [], 0
    if debug:
        assert islogical(recursive), 'recursive should be a logical variable: {}'.format(recursive)
        assert depth is None or (isinteger(depth) and depth >= 1), 'input depth is not correct {}'.format(depth)
        assert ext_filter is None or (islist(ext_filter) and all(isstring(ext_tmp) for ext_tmp in ext_filter)) or isstring(ext_filter), 'extension filter is not correct'
    if isstring(ext_filter): 
        ext_filter = [ext_filter]  # convert to a list

    fulllist = list()
    if depth is None:  # find all files recursively
        recursive = True
        wildcard_prefix = '**'
        if ext_filter is not None:
            for ext_tmp in ext_filter:
                wildcard = os.path.join(wildcard_prefix, '*' + ext_tmp)
                curlist = glob2.glob(os.path.join(folder_path, wildcard))
                if sort: 
                    curlist = sorted(curlist)
                fulllist += curlist
        else:
            wildcard = wildcard_prefix
            curlist = glob2.glob(os.path.join(folder_path, wildcard))
            if sort: 
                curlist = sorted(curlist)
            fulllist += curlist
    else:  # find files based on depth and recursive flag
        wildcard_prefix = '*'
        for index in range(depth-1): 
            wildcard_prefix = os.path.join(wildcard_prefix, '*')
        if ext_filter is not None:
            for ext_tmp in ext_filter:
                wildcard = wildcard_prefix + ext_tmp
                curlist = glob.glob(os.path.join(folder_path, wildcard))
                if sort: 
                    curlist = sorted(curlist)
                fulllist += curlist
        else:
            wildcard = wildcard_prefix
            curlist = glob.glob(os.path.join(folder_path, wildcard))
            if sort: 
                curlist = sorted(curlist)
            fulllist += curlist
        if recursive and depth > 1:
            newlist, _ = load_list_from_folder(folder_path=folder_path, ext_filter=ext_filter, depth=depth-1, recursive=True)
            fulllist += newlist

    fulllist = [os.path.normpath(path_tmp) for path_tmp in fulllist]
    num_elem = len(fulllist)

    # save list to a path
    if save_path is not None:
        save_path = safe_path(save_path)
        if debug: 
            assert is_path_exists(os.path.dirname(save_path)) or os.path.dirname(save_path) == '', 'the file cannot be created'
        with open(save_path, 'w') as file:
            for item in fulllist: 
                file.write('%s\n' % item)
        file.close()

    return fulllist, num_elem