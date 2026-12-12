import React, { createContext, useContext, useState } from 'react';
const cls = (...parts) => parts.filter(Boolean).join(' ');
export function Button({className,variant, size, ...props}) {return <button type="button" {...props} className={cls('dcalc-btn',className)} />;}
export function Input({className,...props}) {return <input {...props} className={cls('dcalc-input',className)} />;}
export function ScrollArea({className,...props}) {return <div {...props} className={cls('dcalc-scroll',className)} />;}
export function Badge({className,...props}) {return <span {...props} className={cls('dcalc-badge',className)} />;}
const TabsContext=createContext(null);
export function Tabs({defaultValue,className,children}) {const [value,setValue]=useState(defaultValue);return <TabsContext.Provider value={{value,setValue}}><div className={className}>{children}</div></TabsContext.Provider>;}
export function TabsList({className,...props}) {return <div {...props} role="tablist" className={className} />;}
export function TabsTrigger({className,value,...props}) {const tab=useContext(TabsContext);return <button type="button" role="tab" aria-selected={tab.value===value} onClick={()=>tab.setValue(value)} {...props} className={cls('dcalc-tab',tab.value===value && 'dcalc-active',className)} />;}
export function TabsContent({className,value,...props}) {const tab=useContext(TabsContext);if(tab.value!==value)return null;return <div {...props} role="tabpanel" className={className} />;}
