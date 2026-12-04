# %%
def factor(num):
    factorial=0
    if(num==1):
        return num
    else:
        return num * factor(num-1)

x=4
print ("The factorial of ", x ," is ",factor(x))
    
    

# %%
import re
def check_string(str):
    if re.search('s',str,re.IGNORECASE):
        print ("The string is containing the letter s")
    else:
        print ("The string does not contain letter s")
        

check_string("Samyuktha")     
# %%
class student:
    def fun1(self):
        d="Welcome to World of Python!!"
        return d
    def message(self):
        print("hello")
        y=self.fun1()
        print ("hi",y)
s=student()
s.message()
# %%
x= lambda num:num * 2


print( x(10))
# %% [raw]
# 
# %%
def palindrome(value):
    return value==value[::-1]
    
palindrome("mom")
        
# %%

# %%
